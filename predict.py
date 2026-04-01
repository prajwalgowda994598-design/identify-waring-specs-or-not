import tensorflow as tf
from tensorflow.keras import datasets
import numpy as np
import matplotlib.pyplot as plt
import os

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

def main():
    model_path = 'image_classifier.keras'
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        print("Please run 'python train.py' first to train and save the model.")
        return

    # Load the trained model built in train.py
    print("Loading trained model...")
    model = tf.keras.models.load_model(model_path)
    
    # Load CIFAR-10 dataset again just to grab a test image
    (_, _), (test_images, test_labels) = datasets.cifar10.load_data()
    test_images = test_images / 255.0

    # Pick a random image from the test set for prediction
    image_index = np.random.randint(0, len(test_images))
    img = test_images[image_index]
    actual_label = class_names[test_labels[image_index][0]]

    # The model expects a batch of images as input, so we add an extra dimension
    img_array = tf.expand_dims(img, 0)

    # Perform prediction
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    predicted_label = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    print(f"\n--- Prediction Results ---")
    print(f"Actual Class:    {actual_label}")
    print(f"Predicted Class: {predicted_label} ({confidence:.2f}% confidence)")

    # Save the output image as a plot showing the result
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_label} ({confidence:.2f}%)\nActual: {actual_label}")
    plt.axis("off")
    plt.savefig('prediction_result.png')
    print("Saved prediction result plot to 'prediction_result.png'.")

if __name__ == "__main__":
    main()
