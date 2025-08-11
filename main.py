# main.py
import os
import json
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)

# Paths
working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(working_dir, "trained_model", "aicrop1_trainedmodel.h5")
class_indices_path = os.path.join(working_dir, "class_indices.json")
class_recc_indices_path = os.path.join(working_dir, "class_recc_indices.json")
class_pest_indices_path = os.path.join(working_dir, "class_pest_indices.json")

# Load the model and mappings safely
try:
    model = tf.keras.models.load_model(model_path)
    class_indices = json.load(open(class_indices_path))
    class_recc_indices = json.load(open(class_recc_indices_path))
    class_pest_indices = json.load(open(class_pest_indices_path))
except Exception as e:
    print(f"Error loading model or JSON files: {e}")
    model, class_indices, class_recc_indices, class_pest_indices = None, {}, {}, {}

# Image preprocessing function
def load_and_preprocess_image(image_file, target_size=(224, 224)):
    try:
        img = Image.open(image_file)
        img = img.convert("RGB")  # Ensure 3-channel RGB (some cameras save as RGBA or grayscale)
        img = img.resize(target_size)
        img_array = np.array(img)

        if len(img_array.shape) == 2:  # Convert grayscale to RGB if needed
            img_array = np.stack((img_array,) * 3, axis=-1)

        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

# Prediction function
def predict(image, indices):
    predictions = model.predict(image)
    predicted_class_index = np.argmax(predictions)
    return indices.get(str(predicted_class_index), "Unknown")

# API Route for classification
@app.route('/classify', methods=['POST'])
def classify():
    try:
        if 'image' in request.files:
            image_file = request.files['image']
        elif 'image_base64' in request.json:
            image_data = base64.b64decode(request.json['image_base64'])
            image_file = BytesIO(image_data)
        else:
            return jsonify({'error': 'No image provided'}), 400

        image = load_and_preprocess_image(image_file)
        if image is None:
            return jsonify({'error': 'Image processing failed'}), 500
        if model is None:
            return jsonify({'error': 'Model not loaded properly'}), 500

        return jsonify({
            'prediction': predict(image, class_indices),
            'recommendation': predict(image, class_recc_indices),
            'pesticides': predict(image, class_pest_indices)
        })
    except Exception as e:
        return jsonify({'error': f'Internal Server Error: {str(e)}'}), 500

@app.route('/<path:filename>')
def serve_file(filename):
    return send_from_directory(working_dir, filename)

if __name__ == '__main__':
    app.run(debug=True)
