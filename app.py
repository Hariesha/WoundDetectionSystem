import os
import uuid
import pickle
import cv2
import numpy as np
import pandas as pd
from flask import (
    Flask, render_template, request, Response,
    url_for, redirect, jsonify
)

app = Flask(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH       = os.path.join(BASE_DIR, 'trained_models', 'woundclassification.pkl')
TREATMENT_PATH   = os.path.join(BASE_DIR, 'static', 'treatment.csv')
TEMP_DIR         = os.path.join(BASE_DIR, 'static', 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)

# ── load model ─────────────────────────────────────────────────────────────────
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# ── load treatment data ────────────────────────────────────────────────────────
treatment_df = pd.read_csv(TREATMENT_PATH)

# ── label → colour map for the result overlay table ───────────────────────────
LABEL_COLORS = {
    'redness':  'red',
    'swelling': 'yellow',
    'necrosis': 'white',
    'pus':      'black',
    'notskin':  'grey',
}

# ── webcam capture (shared across requests) ────────────────────────────────────
camera = None

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera


def generate_frames():
    """MJPEG stream generator."""
    cam = get_camera()
    while True:
        success, frame = cam.read()
        if not success:
            break
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')


# ── feature extraction ─────────────────────────────────────────────────────────
def extract_rgb_peaks(image: np.ndarray):
    """Return (R_peak, G_peak, B_peak) from a BGR image, matching trainModel.py."""
    image = cv2.resize(image, (70, 70))
    chans = cv2.split(image)          # B, G, R order from OpenCV
    peaks = []
    for chan in chans:
        hist  = cv2.calcHist([chan], [0], None, [256], [0, 256])
        peaks.append(int(np.argmax(hist)))
    blue, green, red = peaks
    return red, green, blue           # same column order as CSV: r, g, b


# ── wound analysis ─────────────────────────────────────────────────────────────
def analyse_image(img_path: str):
    """
    Slide a 30×30 window across the resized image, classify each patch,
    and return:
        - result_image_url  : path to the annotated image saved in static/temp
        - detection_counts  : {label: count}
        - treatment_dict    : {label: [list of treatments]}
    """
    image = cv2.imread(img_path)
    if image is None:
        return None, {}, {}

    display = cv2.resize(image.copy(), (420, 420))
    work    = cv2.resize(image,        (420, 420))

    step      = 30
    detected  = set()
    draw_data = []   # (x, y, label) for overlay

    for y in range(0, work.shape[0] - step, step):
        for x in range(0, work.shape[1] - step, step):
            patch = work[y:y + step, x:x + step]
            r, g, b = extract_rgb_peaks(patch)
            label = model.predict([[r, g, b]])[0]
            if label != 'notskin':
                detected.add(label)
                draw_data.append((x, y, label))

    # draw coloured rectangles on the display copy
    COLOR_BGR = {
        'redness':  (0,   0,   255),
        'swelling': (0,   255, 255),
        'necrosis': (255, 255, 255),
        'pus':      (0,   0,   0),
    }
    for (x, y, label) in draw_data:
        color = COLOR_BGR.get(label, (128, 128, 128))
        cv2.rectangle(display, (x, y), (x + step, y + step), color, 2)

    # save annotated image
    fname  = f"result_{uuid.uuid4().hex[:8]}.jpg"
    out_path = os.path.join(TEMP_DIR, fname)
    cv2.imwrite(out_path, display)
    result_image_url = url_for('static', filename=f'temp/{fname}')

    # build treatment dict
    treatment_dict = {}
    for label in detected:
        if label in treatment_df.columns:
            tips = treatment_df[label].dropna().tolist()
            treatment_dict[label.capitalize()] = tips

    if not treatment_dict:
        treatment_dict['No wound detected'] = ['The wound appears healthy. Keep the area clean and dry.']

    return result_image_url, detected, treatment_dict


def build_graph_html(result_image_url: str, detected: set) -> str:
    """Build a simple HTML snippet showing the annotated image + legend."""
    if not result_image_url:
        return '<p class="text-danger">Could not process image.</p>'

    legend_items = ''
    for label, color in LABEL_COLORS.items():
        border = '1px solid #999' if color in ('white', 'yellow') else 'none'
        active = 'opacity:1' if label in detected else 'opacity:0.25'
        legend_items += (
            f'<span style="background:{color};color:{"#000" if color in ("white","yellow") else "#fff"};'
            f'padding:4px 10px;margin:4px;border-radius:4px;border:{border};{active}">'
            f'{label.capitalize()}</span> '
        )

    return f'''
    <div class="text-center">
        <img src="{result_image_url}" class="img-fluid" style="max-height:420px;border:2px solid #ccc;">
        <div class="mt-3">{legend_items}</div>
    </div>
    '''


# ── routes ─────────────────────────────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def index():
    message = None

    if request.method == 'POST':
        img_path = None

        # ── option 1: uploaded file ──────────────────────────────────────────
        if 'woundpic' in request.files and request.files['woundpic'].filename:
            file = request.files['woundpic']
            ext  = os.path.splitext(file.filename)[1].lower()
            if ext not in ('.jpg', '.jpeg', '.png'):
                return render_template('index.html', message='Please upload a JPG or PNG image.')
            fname    = f"upload_{uuid.uuid4().hex[:8]}{ext}"
            img_path = os.path.join(TEMP_DIR, fname)
            file.save(img_path)

        # ── option 2: webcam capture ──────────────────────────────────────────
        elif request.form.get('imagepath'):
            rel      = request.form['imagepath'].lstrip('/')
            img_path = os.path.join(BASE_DIR, rel.replace('/', os.sep))

        if img_path and os.path.exists(img_path):
            result_image_url, detected, treatment_dict = analyse_image(img_path)
            graph_code = build_graph_html(result_image_url, detected)
            return render_template('result.html',
                                   graph_code=graph_code,
                                   treatment_dict=treatment_dict)
        else:
            message = 'No image received. Please upload or capture a wound image.'

    return render_template('index.html', message=message)


@app.route('/video_feed')
def video_feed():
    """MJPEG stream for the live webcam preview."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/captureimage')
def captureimage():
    """Capture one frame from the webcam, save it, return relative URL."""
    cam = get_camera()
    success, frame = cam.read()
    if not success:
        return jsonify('')
    fname    = f"capture_{uuid.uuid4().hex[:8]}.jpg"
    abs_path = os.path.join(TEMP_DIR, fname)
    cv2.imwrite(abs_path, frame)
    rel_url  = f'static/temp/{fname}'
    return rel_url


@app.route('/aboutus')
def aboutus():
    return render_template('aboutus.html')


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
