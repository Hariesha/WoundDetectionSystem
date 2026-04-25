import os
import cv2
from skimage.segmentation import slic,mark_boundaries
from skimage.util import img_as_float
import numpy as np
from keras.preprocessing.image import ImageDataGenerator, img_to_array

def myImageDataGenerator(img,prefix,path):
    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    datagen = ImageDataGenerator(rotation_range=40,width_shift_range=0.2,height_shift_range=0.2,
                                 shear_range=0.2,zoom_range=0.2,horizontal_flip=True,fill_mode='nearest')
    x = img_to_array(img)
    x = x.reshape((1,) + x.shape)
    i = 0
    for batch in datagen.flow(x, batch_size=1,save_to_dir=path, save_prefix=prefix, save_format='jpg'):
        i += 1
        if i > 5:
            break

for img in os.listdir('raw_image'):
    image=cv2.imread('raw_image/'+img)
    img=cv2.resize(image,dsize=(70 , 70))
    try:
        key = int(input("\n1. Not Skin\n2. Swelling\n3. Necrosis\n4. Redness\n5. Pus\n6. Exit\n-----\nenter option:"))
        if key == 1:
            myImageDataGenerator(img, 'notskin', 'datasets')
        elif key == 2:
            myImageDataGenerator(img, 'swelling', 'datasets')
        elif key == 3:
            myImageDataGenerator(img, 'necrosis', 'datasets')
        elif key == 4:
            myImageDataGenerator(img, 'redness', 'datasets')
        elif key == 5:
            myImageDataGenerator(img, 'pus', 'datasets')
        elif key == 6:
            break
        else:
            pass
        cv2.destroyAllWindows()
    except:
        print("unable to process the image")
        pass