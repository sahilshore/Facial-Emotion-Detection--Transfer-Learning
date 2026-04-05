import cv2
import numpy as np  
import tensorflow as tf  
from tensorflow.keras.preprocessing.image import img_to_array

# Load your pre-trained model   
model = tf.keras.models.load_model(r'D:\Documents\Deep Learning\DL_Projects\EmotionDetection\Facial Emotion Detection\ResNet50_Transfer_Learning\Custom_CNN_model.keras')

# Emotion labels   
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
