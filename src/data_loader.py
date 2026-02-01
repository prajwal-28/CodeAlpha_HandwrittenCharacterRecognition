import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

def get_mapping():
    """
    Returns a dictionary mapping class indices to characters for EMNIST balanced dataset.
    EMNIST Balanced has 47 classes:
    0-9: Digits
    10-35: Uppercase letters
    36-46: Lowercase letters (merging those that look like uppercase)
    """
    mapping = {}
    
    # Digits 0-9
    for i in range(10):
        mapping[i] = str(i)
        
    # Uppercase A-Z (indices 10-35)
    for i in range(26):
        mapping[i + 10] = chr(65 + i)
        
    # Lowercase letters (indices 36-46)
    # The balanced split has specific lowercase letters: 'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
    lowercase_chars = ['a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't']
    for i, char in enumerate(lowercase_chars):
        mapping[i + 36] = char
        
    return mapping

def load_data():
    """
    Loads EMNIST balanced dataset using tensorflow-datasets, normalizes, reshapes, and one-hot encodes labels.
    """
    print("Loading EMNIST balanced dataset using TFDS...")
    
    # Load dataset
    # We load it as supervised (image, label) and batch_size=-1 to get full numpy arrays
    ds_train, ds_test = tfds.load(
        'emnist/balanced', 
        split=['train', 'test'], 
        as_supervised=True, 
        batch_size=-1,
        shuffle_files=False # Deterministic loading
    )
    
    # Convert to numpy
    train_images, train_labels = tfds.as_numpy(ds_train)
    test_images, test_labels = tfds.as_numpy(ds_test)
    
    # Normalize pixel values to be between 0 and 1
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0
    
    # TFDS images are (N, 28, 28, 1) but might be rotated 90 degrees clockwise and flipped depending on source.
    # EMNIST in TFDS is typically rotated. We will check this visually. 
    # Usually we need transpose.
    # Let's verify with the visualizer.
    # Commonly: (transpose -> flip)
    train_images = np.transpose(train_images, (0, 2, 1, 3))
    test_images = np.transpose(test_images, (0, 2, 1, 3))
    
    # One-hot encode labels
    num_classes = 47
    train_labels = tf.keras.utils.to_categorical(train_labels, num_classes)
    test_labels = tf.keras.utils.to_categorical(test_labels, num_classes)
    
    print(f"Training data shape: {train_images.shape}")
    print(f"Test data shape: {test_images.shape}")
    
    return (train_images, train_labels), (test_images, test_labels)

def verify_data_loading():
    """
    Loads data and displays 5 random images with labels to verify correctness.
    """
    try:
        (train_images, train_labels), _ = load_data()
        mapping = get_mapping()
        
        # Select 5 random indices
        indices = np.random.randint(0, train_images.shape[0], 5)
        
        plt.figure(figsize=(15, 3))
        
        for i, idx in enumerate(indices):
            image = train_images[idx]
            label_one_hot = train_labels[idx]
            label_idx = np.argmax(label_one_hot)
            char_label = mapping.get(label_idx, 'Unknown')
            
            plt.subplot(1, 5, i + 1)
            # Reshape to 2D for display
            plt.imshow(image.reshape(28, 28), cmap='gray')
            plt.title(f"Label: {char_label} ({label_idx})")
            plt.axis('off')
        
        plt.show()
        print("Verification complete. Check the popup window for images.")
    except Exception as e:
        print(f"An error occurred during verification: {e}")

if __name__ == "__main__":
    verify_data_loading()
