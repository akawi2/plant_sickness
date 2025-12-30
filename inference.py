# simple_inference.py
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Define your exact prediction function
def predict(model, img, class_names):
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    predictions = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence

def load_image(image_path, target_size=(256, 256)):
    """Load and preprocess an image"""
    img = tf.keras.preprocessing.image.load_img(
        image_path, 
        target_size=target_size
    )
    return img

def main():
    # Load your saved model
    model = tf.keras.models.load_model('best_model.keras')
    
    # Define your class names (make sure these match your training)
    class_names = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']  # Replace with actual names
    
    # Example image path
    image_path = 'blight.jpg'
    
    # Load the image
    img = load_image(image_path)
    
    # Make prediction using your exact function
    predicted_class, confidence = predict(model, img, class_names)
    
    print(f"Image: {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence}%")
    
    # You can also show probabilities for all classes
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    predictions = model.predict(img_array, verbose=0)[0]
    
    print("\nAll probabilities:")
    for i, prob in enumerate(predictions):
        print(f"{class_names[i]}: {prob:.2%}")

if __name__ == "__main__":
    main()  
    
    
