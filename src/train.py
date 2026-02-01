import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from data_loader import load_data
from model import build_model

def train():
    # 1. Load Data
    print("Loading data...")
    (train_images, train_labels), (test_images, test_labels) = load_data()
    
    # 2. Build Model
    print("Building model...")
    num_classes = 47
    model = build_model(num_classes)
    
    # 3. Callbacks
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    checkpoint_path = os.path.join('models', 'best_model.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=3,
        verbose=1,
        restore_best_weights=True
    )
    
    callbacks = [checkpoint, early_stopping]
    
    # 4. Training
    print("Starting training...")
    history = model.fit(
        train_images, train_labels,
        epochs=15,
        batch_size=128,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )
    
    # 5. Evaluation
    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=1)
    print(f"\nFinal Test Accuracy: {test_acc:.4f}")
    
    # 6. Plotting
    plot_history(history)
    
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs = range(1, len(acc) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation Accuracy')
    plt.title('Accuracy vs Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation Loss')
    plt.title('Loss vs Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training history plot saved as 'training_history.png'")

if __name__ == "__main__":
    train()
