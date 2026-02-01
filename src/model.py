import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def build_model(num_classes=47):
    """
    Builds the CNN model for handwritten character recognition.
    
    Architecture:
    - Input: (28, 28, 1)
    - Conv2D: 32 filters, 3x3
    - MaxPooling2D: 2x2
    - Conv2D: 64 filters, 3x3
    - MaxPooling2D: 2x2
    - Conv2D: 128 filters, 3x3
    - MaxPooling2D: 2x2
    - Dropout: 0.5
    - Flatten
    - Dense: 128 units
    - Output: num_classes units
    """
    model = Sequential([
        # First Convolutional Block
        # Default padding is 'valid', so 28x28 -> 26x26
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        # 26x26 -> 13x13
        MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        # 13x13 -> 11x11
        Conv2D(64, (3, 3), activation='relu'),
        # 11x11 -> 5x5 (floor(11/2) = 5)
        MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        # 5x5 -> 3x3
        Conv2D(128, (3, 3), activation='relu'),
        # 3x3 -> 1x1 (floor(3/2) = 1)
        MaxPooling2D((2, 2)),
        
        # Classification Block
        Dropout(0.5),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    model = build_model()
    model.summary()
