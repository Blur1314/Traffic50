# Welcome to Traffic50 👋

The **Traffic** project is a computer vision deep learning challenge from Harvard's **CS50's Introduction to Artificial Intelligence with Python** that trains a Convolutional Neural Network (CNN) with TensorFlow and Keras to classify traffic signs across 43 categories. Given a dataset directory of numbered class folders containing images, the program loads and resizes images, builds and trains a multi-class neural network, evaluates test accuracy, and optionally saves the trained model to disk for reuse.

## ✨ Key Features

- **Dataset Loading & Preprocessing (`load_data`):** Reads images from subdirectories `0` through `NUM_CATEGORIES - 1` using OpenCV (`cv2`), resizes them to `(IMG_WIDTH, IMG_HEIGHT)`, and pairs image arrays with integer category labels.
- **Convolutional Neural Network (`get_model`):** Constructs a sequential CNN using convolutional and max-pooling layers (`Conv2D`, `MaxPooling2D`), flattening (`Flatten`), dense hidden layers with dropout regularization (`Dense`, `Dropout`), and a `NUM_CATEGORIES`-unit `softmax` output layer.
- **Training & Evaluation Pipeline (`main`):** Splits data into training and testing sets via `train_test_split`, trains with `model.fit`, evaluates with `model.evaluate`, and supports saving a trained model when a file path argument is provided.

## 📁 Project Structure

```text
traffic/
├── gtsrb/              # Traffic sign image dataset organized by category folder (0..42)
├── traffic.py          # Data loading, CNN model architecture, training, and evaluation
├── requirements.txt    # Python dependencies (opencv-python, scikit-learn, tensorflow)
└── README.md           # Project overview and usage guide
