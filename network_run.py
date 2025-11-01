import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from skimage import exposure

# Load and preprocess images
def preprocess_image(image_path, target_size):
    img = load_img(image_path, color_mode="grayscale", target_size=target_size)
    img_array = img_to_array(img) / 255.0  # Normalize to [0, 1]
    return img_array

# CLAHE Contrast Enhancement
def enhance_contrast(image):
    return exposure.equalize_adapthist(image, clip_limit=0.03)

# Load trained model
model_path = "dual_input_watermarking_model_improved.h5"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' not found.")
model = load_model(model_path, compile=False)

# Test the model
def test_model(cover_image_path, watermark_image_path):
    image_size = (128, 128)

    cover_image = preprocess_image(cover_image_path, image_size)
    watermark_image = preprocess_image(watermark_image_path, image_size)

    cover_image = np.expand_dims(cover_image, axis=0)
    watermark_image = np.expand_dims(watermark_image, axis=0)

    # Embed watermark
    watermarked_image = model.predict([cover_image, watermark_image])

    # Extract watermark
    extracted_watermark = model.predict([watermarked_image, cover_image])
    extracted_watermark_enhanced = enhance_contrast(extracted_watermark[0].squeeze())

    # Calculate Metrics
    psnr_cover_vs_watermarked = psnr(cover_image[0].squeeze(), extracted_watermark_enhanced, data_range=1.0)
    ssim_cover_vs_watermarked = ssim(cover_image[0].squeeze(), extracted_watermark_enhanced, data_range=1.0)

    psnr_watermark_vs_extracted = psnr(watermark_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
    ssim_watermark_vs_extracted = ssim(watermark_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)

    print(f"PSNR (Cover Image vs. Watermarked Image): {psnr_cover_vs_watermarked:.2f} dB")
    print(f"SSIM (Cover Image vs. Watermarked Image): {ssim_cover_vs_watermarked:.4f}")
    print(f"PSNR (Watermark Image vs. Extracted Watermark): {psnr_watermark_vs_extracted:.2f} dB")
    print(f"SSIM (Watermark Image vs. Extracted Watermark): {ssim_watermark_vs_extracted:.4f}")

    # Display Results
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 4, 1)
    plt.title("Cover Image")
    plt.imshow(cover_image[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Watermark Image")
    plt.imshow(watermark_image[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Watermarked Image")
    plt.imshow(extracted_watermark_enhanced, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Extracted Watermark")
    plt.imshow(watermarked_image[0].squeeze(), cmap="gray")
    plt.axis("off")

    

    


    plt.show()

# Example usage
test_model("test_set/dogs/dog.4001.jpg", "test_set/cats/cat.4001.jpg")