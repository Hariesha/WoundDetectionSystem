import os
import numpy as np
import pandas as pd
import cv2
from sklearn.neighbors import KNeighborsClassifier
import pickle

def color_histogram_of_training_image(img_name,filename):
    filename=filename[0:3]
    if 'not' == filename:
        data_source = 'notskin'
    elif 'swe' == filename:
        data_source = 'swelling'
    elif 'red' == filename:
        data_source = 'redness'
    elif 'nec' == filename:
        data_source = 'necrosis'
    elif 'pus' == filename:
        data_source = 'pus'

    # load the image
    image = cv2.imread(img_name)
    image=cv2.resize(image,dsize=(70,70))
    chans = cv2.split(image)
    colors = ('b', 'g', 'r')
    features = []
    feature_data = ''
    counter = 0
    for (chan, color) in zip(chans, colors):
        counter = counter + 1

        hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
        features.extend(hist)

        # find the peak pixel values for R, G, and B
        elem = np.argmax(hist)

        if counter == 1:
            blue = str(elem)
        elif counter == 2:
            green = str(elem)
        elif counter == 3:
            red = str(elem)
            feature_data = red + ',' + green + ',' + blue
    with open('woundclassificationdata.csv', 'a') as myfile:
        myfile.write(feature_data + ',' + data_source + '\n')

def training():
    with open('woundclassificationdata.csv', 'w') as myfile:
        myfile.write('r,g,b,outcome' + '\n')
    for f in os.listdir('./datasets'):
        color_histogram_of_training_image('./datasets/' + f,f)
training()
print ('training data is ready')
dataset=pd.read_csv('woundclassificationdata.csv')
model=KNeighborsClassifier(n_neighbors=3)
x=dataset.drop('outcome',axis=1)
y=dataset['outcome']
model=model.fit(x,y)
with open('../trained_models/woundclassification.pkl', 'wb') as f:
    pickle.dump(model, f)
print('model training completed')