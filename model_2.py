import numpy as np
import os 
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from skimage import exposure

from tensorflow.keras.applications.vgg16 import VGG16   

# Parameters
image_size = (128, 128)  # Target size for images
batch_size = 8
epochs = 5  # Increased epochs
learning_rate = 0.0001  # Reduced learning rate

# Create VGG16 model for perceptual loss
vgg = VGG16(include_top=False, weights='imagenet', input_shape=(128, 128, 3))
vgg = Model(inputs=vgg.input, outputs=vgg.get_layer('block3_conv3').output)
vgg.trainable = False

# Dual-Input U-Net Model Architecture
def dual_input_unet_model(input_shape):
    # Inputs
    cover_input = Input(input_shape, name="cover_input")
    watermark_input = Input(input_shape, name="watermark_input")

    # Concatenate inputs along the channel dimension
    combined_input = concatenate([cover_input, watermark_input], axis=-1)

    # Encoder
    conv1 = Conv2D(128, 3, activation='relu', padding='same')(combined_input)  # Increased filters
    conv1 = Conv2D(128, 3, activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = Conv2D(256, 3, activation='relu', padding='same')(pool1)  # Increased filters
    conv2 = Conv2D(256, 3, activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = Conv2D(512, 3, activation='relu', padding='same')(pool2)  # Increased filters
    conv3 = Conv2D(512, 3, activation='relu', padding='same')(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    # Bottleneck
    conv4 = Conv2D(1024, 3, activation='relu', padding='same')(pool3)  # Increased filters
    conv4 = Conv2D(1024, 3, activation='relu', padding='same')(conv4)

    # Decoder
    up5 = UpSampling2D(size=(2, 2))(conv4)
    up5 = Conv2D(512, 2, activation='relu', padding='same')(up5)
    merge5 = concatenate([conv3, up5], axis=3)
    conv5 = Conv2D(512, 3, activation='relu', padding='same')(merge5)
    conv5 = Conv2D(512, 3, activation='relu', padding='same')(conv5)

    up6 = UpSampling2D(size=(2, 2))(conv5)
    up6 = Conv2D(256, 2, activation='relu', padding='same')(up6)
    merge6 = concatenate([conv2, up6], axis=3)
    conv6 = Conv2D(256, 3, activation='relu', padding='same')(merge6)
    conv6 = Conv2D(256, 3, activation='relu', padding='same')(conv6)

    up7 = UpSampling2D(size=(2, 2))(conv6)
    up7 = Conv2D(128, 2, activation='relu', padding='same')(up7)
    merge7 = concatenate([conv1, up7], axis=3)
    conv7 = Conv2D(128, 3, activation='relu', padding='same')(merge7)
    conv7 = Conv2D(128, 3, activation='relu', padding='same')(conv7)

    # Output
    outputs = Conv2D(1, 1, activation='sigmoid')(conv7)

    model = Model(inputs=[cover_input, watermark_input], outputs=outputs)
    return model

# Perceptual Loss using VGG16
def perceptual_loss(y_true, y_pred):
    y_true_3ch = tf.image.grayscale_to_rgb(y_true)
    y_pred_3ch = tf.image.grayscale_to_rgb(y_pred)
    
    vgg_true = vgg(y_true_3ch)
    vgg_pred = vgg(y_pred_3ch)
    
    # Check for NaN values using TensorFlow operations
    tf.debugging.assert_all_finite(vgg_true, "VGG output contains NaN or infinite values.")
    tf.debugging.assert_all_finite(vgg_pred, "VGG output contains NaN or infinite values.")
    
    return tf.reduce_mean(tf.square(vgg_true - vgg_pred))

# SSIM Loss
def ssim_loss(y_true, y_pred):
    ssim_value = tf.image.ssim(y_true, y_pred, max_val=1.0)
    tf.debugging.assert_all_finite(ssim_value, "SSIM computation produced NaN or infinite values.")
    return 1 - tf.reduce_mean(ssim_value)

# NC Loss
def nc_loss(y_true, y_pred):
    denominator = (tf.sqrt(tf.reduce_sum(y_true ** 2)) * tf.sqrt(tf.reduce_sum(y_pred ** 2)))
    denominator = tf.maximum(denominator, 1e-7)  # Add a small epsilon to avoid division by zero
    correlation = tf.reduce_sum(y_true * y_pred) / denominator
    tf.debugging.assert_all_finite(correlation, "NC computation produced NaN or infinite values.")
    return 1 - correlation

# Combined Loss
def combined_loss(y_true, y_pred):
    return 0.2 * perceptual_loss(y_true, y_pred) + 0.2 * ssim_loss(y_true, y_pred) + 0.6 * nc_loss(y_true, y_pred)  # Adjusted weights

# Load and preprocess images
def preprocess_image(image_path, target_size):
    img = load_img(image_path, color_mode="grayscale", target_size=target_size)
    img_array = img_to_array(img) / 255.0  # Normalize to [0, 1]
    
    # Check for NaN or infinite values
    if np.isnan(img_array).any() or np.isinf(img_array).any():
        raise ValueError(f"Image {image_path} contains NaN or infinite values.")
    
    return img_array

# Load dataset (replace with your dataset)
def load_dataset(cover_dir, watermark_dir, target_size):
    cover_images = []
    watermark_images = []
    for cover_path, watermark_path in zip(sorted(os.listdir(cover_dir)), sorted(os.listdir(watermark_dir))):
        cover_image = preprocess_image(os.path.join(cover_dir, cover_path), target_size)
        watermark_image = preprocess_image(os.path.join(watermark_dir, watermark_path), target_size)
        cover_images.append(cover_image)
        watermark_images.append(watermark_image)
    return np.array(cover_images), np.array(watermark_images)

# Build and compile the model
input_shape = (128, 128, 1)
model = dual_input_unet_model(input_shape)
optimizer = Adam(learning_rate=learning_rate, clipvalue=1.0)
model.compile(optimizer=optimizer, loss=combined_loss)

# Load dataset
cover_dir = "dogs"
watermark_dir = "cats"
cover_images, watermark_images = load_dataset(cover_dir, watermark_dir, image_size)

# Add batch dimension
cover_images = np.expand_dims(cover_images, axis=-1)  # Shape: (num_samples, 128, 128, 1)
watermark_images = np.expand_dims(watermark_images, axis=-1)  # Shape: (num_samples, 128, 128, 1)

# Train the model
class NanDetectorCallback(tf.keras.callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        if logs is not None and any(tf.math.is_nan(v) for v in logs.values()):
            print(f"NaN detected in batch {batch}")
            self.model.stop_training = True

model.fit([cover_images, watermark_images], watermark_images, batch_size=batch_size, epochs=epochs, validation_split=0.2, callbacks=[NanDetectorCallback()])

# Save the model
model.save("dual_input_watermarking_model_improved_2.h5") 

# Test the model
def test_model(cover_image_path, watermark_image_path):
    cover_image = preprocess_image(cover_image_path, image_size)
    watermark_image = preprocess_image(watermark_image_path, image_size)

    # Add batch dimension
    cover_image = np.expand_dims(cover_image, axis=0)
    watermark_image = np.expand_dims(watermark_image, axis=0)

    # Embed watermark
    watermarked_image = model.predict([cover_image, watermark_image])

    # Extract watermark
    extracted_watermark = model.predict([watermarked_image, cover_image])

    # Calculate SSIM and NC
    ssim_value = ssim(watermark_image[0].squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
    nc_value = np.sum(watermark_image[0].squeeze() * extracted_watermark[0].squeeze()) / (np.sqrt(np.sum(watermark_image[0].squeeze() ** 2)) * np.sqrt(np.sum(extracted_watermark[0].squeeze() ** 2)))

    print(f"SSIM (Watermark vs. Extracted Watermark): {ssim_value:.4f}")
    print(f"NC (Watermark vs. Extracted Watermark): {nc_value:.4f}")

    # Display results
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.title("Cover Image")
    plt.imshow(cover_image[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Watermarked Image")
    plt.imshow(watermarked_image[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)    
    plt.title("Extracted Watermark")
    plt.imshow(extracted_watermark[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.show()

# Test the model
test_model("test_set\dogs\dog.4001.jpg", "test_set\cats\cat.4001.jpg")