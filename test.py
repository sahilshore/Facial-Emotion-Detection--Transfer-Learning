+# Import necessary libraries
from keras.models import load_model
from keras.utils import img_to_array
import cv2
import numpy as np

# Initialize the face classifier
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the pre-trained emotion classification model
classifier = load_model(r'D:\Documents\Deep Learning\DL_Projects\EmotionDetection\Facial Emotion Detection\ResNet50_Transfer_Learning\Custom_CNN_model.keras')

# Define list of emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Start capturing video from webcam
cap = cv2.VideoCapture(0)

while True:
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Process each detected face
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)

        # Extract face ROI from original (color) frame
        roi_color = frame[y:y+h, x:x+w]

        if roi_color.size == 0:
            continue  # skip if region is invalid

        # Preprocess for model input
        roi = cv2.resize(roi_color, (224, 224))
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi = roi.astype('float32') / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)  # Shape: (1, 224, 224, 3)

        # Predict emotion
        prediction = classifier.predict(roi)[0]
        label = emotion_labels[np.argmax(prediction)]
        label_position = (x, y - 10 if y - 10 > 10 else y + 10)

        # Display emotion label
        cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show the frame
    cv2.imshow('Emotion Detector', frame)

    # Break loop on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
