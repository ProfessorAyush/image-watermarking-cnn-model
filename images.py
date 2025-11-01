import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# Parameters
image_size = (128, 128)  # Must match the size used during training
model_path = "dual_input_watermarking_model_improved_2.h5"
model = load_model(model_path, compile=False)

# Folder Setup
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

folders = ["Cover", "Watermark", "Watermarked", "Extracted_Watermark"]
for folder in folders:
    create_folder(folder)

# Preprocess an image
def preprocess_image(image_path, target_size):
    img = load_img(image_path, color_mode="grayscale", target_size=target_size)
    return img_to_array(img) / 255.0

# Process images and save results
def process_images(cat_images, dog_images):
    for idx, (cat_img, dog_img) in enumerate(zip(cat_images, dog_images)):
        cover_image = preprocess_image(cat_img, image_size)
        watermark_image = preprocess_image(dog_img, image_size)

        # Add batch dimension
        cover_image = np.expand_dims(cover_image, axis=0)
        watermark_image = np.expand_dims(watermark_image, axis=0)

        # Embed watermark
        watermarked_image = model.predict([cover_image, watermark_image])

        # Extract watermark
        extracted_watermark = model.predict([watermarked_image, cover_image])

        # Save images
        cv2.imwrite(f"Cover/cat.{idx + 1}.png", cover_image[0] * 255)
        cv2.imwrite(f"Watermark/dog.{idx + 1}.png", watermark_image[0] * 255)
        cv2.imwrite(f"Watermarked/watermarked_{idx + 1}.png", watermarked_image[0] * 255)
        cv2.imwrite(f"Extracted_Watermark/extracted_{idx + 1}.png", extracted_watermark[0] * 255)

# Load 9 cat and 9 dog images
def load_sample_images():
    cat_images = [f"cats/cat.{i}.jpg" for i in range(1, 10)]
    dog_images = [f"dogs/dog.{i}.jpg" for i in range(1, 10)]
    return cat_images, dog_images

# Main Function
if __name__ == "__main__":
    cat_images, dog_images = load_sample_images()
    process_images(cat_images, dog_images)
    print("Images processed and saved successfully!")