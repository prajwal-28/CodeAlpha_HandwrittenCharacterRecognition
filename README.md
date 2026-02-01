# Handwritten Character Recognition 

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42-red?logo=streamlit&logoColor=white)

## Overview

This project is a Deep Learning application designed to recognize handwritten characters with high accuracy. Built during my internship, it utilizes a Convolutional Neural Network (CNN) trained on the **EMNIST Balanced** dataset. The model successfully classifies **47 distinct classes**, covering both digits (0-9) and alphabets (A-Z). A user-friendly web interface built with Streamlit allows users to draw characters and get real-time predictions.

## Tech Stack

*   **Language**: Python
*   **Deep Learning**: TensorFlow / Keras
*   **Computer Vision**: OpenCV
*   **Web Framework**: Streamlit
*   **Data Manipulation**: NumPy, Pandas

## Model Architecture

The core of the application is a robust Convolutional Neural Network (CNN) architecture designed for image classification tasks:

*   **Input Layer**: Accepts 28x28 grayscale images.
*   **Convolutional Layers**: 3 Conv2D layers with ReLU activation to extract features (edges, curves, shapes).
*   **Pooling Layers**: MaxPooling2D layers to reduce spatial dimensions and computation.
*   **Regularization**: Dropout (0.5) layer to prevent overfitting.
*   **Fully Connected Layer**: Dense layer with ReLU activation.
*   **Output Layer**: Softmax activation with 47 units for multi-class classification.

## Performance

The model was trained and evaluated on the EMNIST Balanced dataset.

*   **Test Accuracy**: ~84.5%
*   **Dataset**: EMNIST Balanced (Digits & Letters)

## Installation & Usage

Follow these steps to set up the project locally:

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Handwritten-Character-Recognition.git
cd Handwritten-Character-Recognition
```

### 2. Initialize a Virtual Environment
```bash
python -m venv venv
```
*   **Windows**: `.\venv\Scripts\activate`
*   **Mac/Linux**: `source venv/bin/activate`

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run src/app.py
```

## Project Structure

```
Handwritten-Character-Recognition/
├── data/                   # Dataset storage (EMNIST)
├── models/                 # Saved trained models (.h5)
│   └── best_model.h5       # The high-accuracy trained model
├── notebooks/              # Jupyter notebooks for experimentation
├── src/                    # Source code directory
│   ├── app.py              # Main Streamlit application
│   ├── data_loader.py      # Data loading and preprocessing logic
│   ├── model.py            # CNN model definition
│   └── train.py            # Model training script
├── .gitignore              # Files/folders to be ignored by git
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Future Scope

While the current version handles individual characters effectively, future updates aim to expand the capabilities:

*   **Word Segmentation**: develop logic to segment individual characters from a full handwritten word.
*   **Sentence Recognition**: Integrate sequence models (like LSTMs or Transformers) to recognize complete sentences and handwritten text paragraphs.
