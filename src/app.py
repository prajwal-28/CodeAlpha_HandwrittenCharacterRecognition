import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
from data_loader import get_mapping

# Set page config
st.set_page_config(page_title="Handwritten Character Recognition", layout="wide")

@st.cache_resource
def load_trained_model():
    """Load the trained model from disk."""
    model_path = 'models/best_model.h5'
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def smart_resize(image, target_size=28):
    """
    Resize image to target_size while maintaining aspect ratio and centering the content.
    Standard EMNIST/MNIST preprocessing: content fits in 20x20 box centered in 28x28.
    """
    # Find contours of the non-black content
    coords = cv2.findNonZero(image)
    if coords is None:
        return np.zeros((target_size, target_size), dtype=np.float32)

    x, y, w, h = cv2.boundingRect(coords)
    
    # Crop the bounding box
    crop = image[y:y+h, x:x+w]
    
    # Calculate scale needed to fit into 20x20 box (leaving 4px padding on all sides)
    max_dim = 20
    scale = max_dim / max(w, h)
    
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize the cropped image
    resized_crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create a black canvas of target size
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    
    # Calculate centering offsets
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    
    # Paste the resized content
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized_crop
    
    return canvas

def process_image(image_data):
    """
    Process the canvas image to match model input requirements.
    Input: RGBA image from canvas
    Output: (1, 28, 28, 1) normalized numpy array
    """
    if image_data is None:
        return None
        
    # Convert RGBA to grayscale
    gray = cv2.cvtColor(image_data.astype('uint8'), cv2.COLOR_RGBA2GRAY)
    
    # Apply smart resizing
    processed_image = smart_resize(gray, target_size=28)
    
    # Normalize images
    normalized = processed_image.astype('float32') / 255.0
    
    # Reshape to (1, 28, 28, 1)
    input_data = normalized.reshape(1, 28, 28, 1)
    
    return input_data

def main():
    st.title("Handwritten Character Recognition")
    st.markdown("Draw a digit or a letter (A-Z, a-z) in the canvas below and click 'Predict'.")

    # Load model
    model = load_trained_model()
    mapping = get_mapping()

    if model is None:
        st.warning("Model not found. Please train the model first by running `python src/train.py`.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Draw Here")
        # Create a canvas component
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",  # Fixed fill color with some opacity
            stroke_width=15,
            stroke_color="#FFFFFF",
            background_color="#000000",
            update_streamlit=True,
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )

    with col2:
        st.subheader("Prediction")
        
        if st.button('Predict'):
            if canvas_result.image_data is not None:
                # Process image
                input_data = process_image(canvas_result.image_data)
                
                # Predict
                prediction = model.predict(input_data)
                predicted_class_idx = np.argmax(prediction)
                predicted_char = mapping.get(predicted_class_idx, "Unknown")
                confidence = np.max(prediction) * 100
                
                # Display Result
                st.markdown(f"<h1 style='text-align: center; color: green;'>{predicted_char}</h1>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: center;'>Confidence: {confidence:.2f}%</p>", unsafe_allow_html=True)
                
                # Top 3 probabilities
                st.write("---")
                st.write("Top 3 Predictions:")
                
                top_3_indices = np.argsort(prediction[0])[-3:][::-1]
                top_3_probs = prediction[0][top_3_indices]
                
                top_predictions = {mapping.get(idx, str(idx)): prob for idx, prob in zip(top_3_indices, top_3_probs)}
                st.bar_chart(top_predictions)
                
                # Debug: Show processed image being fed to model
                with st.expander("See processed input"):
                    st.image(input_data.reshape(28, 28), caption="Processed Input (28x28)", width=150)
            else:
                st.warning("Please draw something first!")

if __name__ == "__main__":
    main()
