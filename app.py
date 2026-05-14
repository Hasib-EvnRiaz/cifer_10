import gradio as gr
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import os

# CIFAR-10 class names
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Path to trained model
MODEL_PATH = "improved_cifar10_cnn.keras"

# Load the trained model
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print(f"Warning: Model file '{MODEL_PATH}' not found.")
        print("Please place the model file in the same folder as app.py.")
except Exception as e:
    print("Error loading model:", e)


def preprocess_image(image):
    """
    Preprocess uploaded image for CIFAR-10 model.
    """
    # Convert image to RGB (handles grayscale and RGBA images)
    image = image.convert("RGB")

    # Resize to 32x32 (CIFAR-10 input size)
    image = image.resize((32, 32), Image.Resampling.LANCZOS)

    # Convert to numpy array
    img_array = np.array(image, dtype=np.float32)

    # Add batch dimension: (1, 32, 32, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def predict_image(image):
    """
    Predict the class of the uploaded image.

    Returns:
        Dictionary containing class probabilities.
    """
    try:
        if image is None:
            return {"No image uploaded": 1.0}

        if model is None:
            return {"Model not loaded": 1.0}

        # Preprocess image
        img_array = preprocess_image(image)

        # Get model predictions
        predictions = model.predict(img_array, verbose=0)

        # If model output is logits, convert to probabilities
        probabilities = tf.nn.softmax(predictions[0]).numpy()

        # Convert to Python dictionary
        results = {
            CLASSES[i]: float(probabilities[i])
            for i in range(len(CLASSES))
        }

        return results

    except Exception as e:
        print("Prediction error:", e)
        return {"Prediction Error": 1.0}


# Example images (optional)
example_images = []
example_path = "cifar10/test/frog/1034_frog.png"
if os.path.exists(example_path):
    example_images = [[example_path]]


# Create Gradio interface (compatible with Gradio 6.x)
demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Label(
        num_top_classes=10,
        label="Prediction Results"
    ),
    title="CIFAR-10 Image Classifier",
    description="""
Upload an image and the trained CNN model will classify it into one of the
10 CIFAR-10 categories:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck
""",
    examples=example_images if example_images else None
)


# Launch the application
if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(),   # Gradio 6.x এ theme এখানে দিতে হয়
        share=True                # Public link তৈরি করবে
    )