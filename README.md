# 🎭 Real-Time Emotion Detection using CNN

A deep learning project that detects human emotions from facial expressions in real-time using a Convolutional Neural Network (CNN) and OpenCV.

## 🧠 How It Works
- Uses a **CNN model** trained on the FER-2013 dataset (7 emotion classes)
- Detects faces using **Haar Cascade Classifier**
- Predicts emotions: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**
- Runs in **full-screen mode** with real-time webcam feed

## 📁 Project Structure
```
├── train.py                          # Training script (CNN model)
├── detect.py                         # Real-time emotion detection
├── my_emotion_model.h5               # Pre-trained model (20 epochs)
├── haarcascade_frontalface_default.xml # Face detection classifier
├── train/                            # Training dataset (not included - see Setup)
└── test/                             # Testing dataset (not included - see Setup)
```

## 🚀 Setup

### 1. Install Dependencies
```bash
pip install tensorflow opencv-python numpy
```

### 2. Download the Dataset
Download the **FER-2013** dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and extract the `train/` and `test/` folders into the project root.

### 3. Train the Model (Optional)
A pre-trained model (`my_emotion_model.h5`) is already included. To retrain:
```bash
python train.py
```

### 4. Run Emotion Detection
```bash
python detect.py
```
Press **'q'** to quit the full-screen view.

## 🛠️ Tech Stack
- **Python 3**
- **TensorFlow / Keras** — CNN model architecture & training
- **OpenCV** — Face detection & webcam feed
- **NumPy** — Image preprocessing

## 📊 Model Architecture
| Layer         | Details              |
|---------------|----------------------|
| Conv2D (32)   | 3x3 kernel, ReLU     |
| MaxPooling2D  | 2x2 pool             |
| Conv2D (64)   | 3x3 kernel, ReLU     |
| MaxPooling2D  | 2x2 pool             |
| Flatten       | —                    |
| Dense (128)   | ReLU                 |
| Dropout (0.5) | Regularization       |
| Dense (7)     | Softmax (7 emotions) |

## 📝 License
This project is open source and available for educational purposes.
