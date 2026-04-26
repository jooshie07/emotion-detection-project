import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# --- STEP 1: RYZEN CPU BOOST ---
# This tells your AMD CPU to use all its "brains" for the video feed
os.environ['TF_NUM_INTRAOP_THREADS'] = '8'
os.environ['TF_NUM_INTEROP_THREADS'] = '8'

# --- STEP 2: LOAD THE BRAIN & TOOLS ---
# Make sure 'my_emotion_model.h5' is in the same folder!
model = load_model('my_emotion_model.h5')
face_haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Labels must be in this exact order
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# --- STEP 3: SETUP FULL SCREEN ---
window_name = 'AI Emotion Detector - Full Screen'
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Start Webcam
cap = cv2.VideoCapture(0)

print("Starting Full Screen Mode... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Stretch the camera to fill a standard 1080p screen
    frame = cv2.resize(frame, (1920, 1080)) 
    
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_haar_cascade.detectMultiScale(gray_img, 1.32, 5)

    for (x, y, w, h) in faces_detected:
        # Draw a thinner, cleaner white box (Modern look)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), thickness=1)
        
        roi_gray = gray_img[y:y+w, x:x+h]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        img_pixels = np.expand_dims(roi_gray, axis=0)
        img_pixels = img_pixels / 255.0

        # Predict Emotion
        predictions = model.predict(img_pixels, verbose=0)
        max_index = np.argmax(predictions[0])
        predicted_emotion = labels[max_index]

        # Bigger, Bold Green Text for Full Screen
        cv2.putText(frame, predicted_emotion, (int(x), int(y-20)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    # Show the output
    cv2.imshow(window_name, frame)

    # Use 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
