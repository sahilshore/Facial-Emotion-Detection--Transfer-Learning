# 🎭 Facial Emotion Detection using Transfer Learning

An AI-powered real-time Facial Emotion Detection system that identifies human emotions from live webcam input using Deep Learning and Computer Vision.

---

## 📌 Project Overview

This project uses a **Transfer Learning-based CNN model** to detect human emotions from facial expressions in real-time. The system captures video from a webcam, detects faces, and predicts emotions such as:

👉 Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise

The model is trained and deployed using **TensorFlow/Keras** and **OpenCV**.

---

## 🎯 Key Features

- 🎥 Real-time emotion detection using webcam
- 🧠 Deep Learning model (Transfer Learning / CNN)
- 😊 Multi-class emotion classification (7 emotions)
- ⚡ Fast and efficient predictions
- 📦 Easy deployment and scalable

---

## 🧠 Model Details

- Architecture: Custom CNN / Transfer Learning  
- Input Size: 224x224 RGB images  
- Framework: TensorFlow / Keras  
- Classes:
  - Angry
  - Disgust
  - Fear
  - Happy
  - Neutral
  - Sad
  - Surprise

---

## 🛠️ Tech Stack

- Python 🐍  
- TensorFlow / Keras  
- OpenCV  
- NumPy  

---

## 📂 Project Structure
    Facial-Emotion-Detection--Transfer-Learning/
    │
    ├── emotion_app.py # Main real-time detection app
    ├── test.py # Model testing script
    ├── emotiondetection.ipynb # Model training notebook
    ├── Deployment.ipynb # Deployment workflow
    ├── models/ # Trained model files (.keras / .h5)
    ├── requirements.txt # Dependencies
    └── README.md



---

## ⚙️ How It Works

1. Capture video from webcam  
2. Detect faces using Haar Cascade Classifier  
3. Extract face region (ROI)  
4. Resize to 224x224 and normalize  
5. Feed into trained CNN model  
6. Predict emotion  
7. Display emotion label on screen  
