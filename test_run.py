import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.util import random_noise
from skimage.transform import rotate, resize
from scipy.ndimage import zoom

# Parameters
image_size = (128, 128)  # Must match the size used during training

# Load the trained model
model_path = "dual_input_watermarking_model_improved_2.h5"  # Path to your trained model
model = load_model(model_path, compile=False)

# Preprocess an image
def preprocess_image(image_path, target_size):
    img = load_img(image_path, color_mode="grayscale", target_size=target_size)
    img_array = img_to_array(img) / 255.0  # Normalize to [0, 1]
    return img_array

# Calculate metrics
def calculate_metrics(cover_image_path, watermark_image_path):
    # Preprocess the input images
    cover_image = preprocess_image(cover_image_path, image_size)
    watermark_image = preprocess_image(watermark_image_path, image_size)

    # Add batch dimension
    cover_image = np.expand_dims(cover_image, axis=0)
    watermark_image = np.expand_dims(watermark_image, axis=0)

    # Embed watermark
    watermarked_image = model.predict([cover_image, watermark_image])

    # Extract watermark
    extracted_watermark = model.predict([watermarked_image, cover_image])

    # Calculate metrics
    psnr_cover_watermarked = psnr(cover_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
    ssim_cover_watermarked = ssim(cover_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
    psnr_watermark_extracted = psnr(watermark_image[0].squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
    ssim_watermark_extracted = ssim(watermark_image[0].squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)

    return psnr_cover_watermarked, ssim_cover_watermarked, psnr_watermark_extracted, ssim_watermark_extracted

# Attack functions
def add_noise(image, mode='gaussian', var=0.01):
    return random_noise(image, mode=mode, var=var)

def crop_image(image, crop_size=(100, 100)):
    h, w = image.shape
    start_h = (h - crop_size[0]) // 2
    start_w = (w - crop_size[1]) // 2
    return image[start_h:start_h + crop_size[0], start_w:start_w + crop_size[1]]

def rotate_image(image, angle=45):
    return rotate(image, angle, resize=False)

def resize_image(image, scale=0.5):
    return zoom(image, zoom=(scale, scale))

# Calculate NC
def calculate_nc(original, attacked):
    return np.corrcoef(original.flatten(), attacked.flatten())[0, 1]

# GUI Application
class WatermarkApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Watermarking Model GUI")
        self.root.geometry("400x300")

        # Cover Image
        self.cover_label = tk.Label(root, text="Cover Image:")
        self.cover_label.grid(row=0, column=0, padx=10, pady=10)
        self.cover_entry = tk.Entry(root, width=30)
        self.cover_entry.grid(row=0, column=1, padx=10, pady=10)
        self.cover_button = tk.Button(root, text="Browse", command=self.browse_cover)
        self.cover_button.grid(row=0, column=2, padx=10, pady=10)

        # Watermark Image
        self.watermark_label = tk.Label(root, text="Watermark Image:")
        self.watermark_label.grid(row=1, column=0, padx=10, pady=10)
        self.watermark_entry = tk.Entry(root, width=30)
        self.watermark_entry.grid(row=1, column=1, padx=10, pady=10)
        self.watermark_button = tk.Button(root, text="Browse", command=self.browse_watermark)
        self.watermark_button.grid(row=1, column=2, padx=10, pady=10)

        # Attack Selection
        self.attack_label = tk.Label(root, text="Select Attack:")
        self.attack_label.grid(row=2, column=0, padx=10, pady=10)
        self.attack_var = tk.StringVar(value="none")
        self.attack_menu = tk.OptionMenu(root, self.attack_var, "none", "noise", "crop", "rotate", "resize")
        self.attack_menu.grid(row=2, column=1, padx=10, pady=10)

        # Run Button
        self.run_button = tk.Button(root, text="Run Model", command=self.run_model)
        self.run_button.grid(row=3, column=1, padx=10, pady=20)

    # Browse for Cover Image
    def browse_cover(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
        self.cover_entry.delete(0, tk.END)
        self.cover_entry.insert(0, file_path)

    # Browse for Watermark Image
    def browse_watermark(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
        self.watermark_entry.delete(0, tk.END)
        self.watermark_entry.insert(0, file_path)

    # Run the Model
    def run_model(self):
        cover_image_path = self.cover_entry.get()
        watermark_image_path = self.watermark_entry.get()

        if not cover_image_path or not watermark_image_path:
            messagebox.showerror("Error", "Please select both cover and watermark images.")
            return

        try:
            # Preprocess the input images
            cover_image = preprocess_image(cover_image_path, image_size)
            watermark_image = preprocess_image(watermark_image_path, image_size)

            # Add batch dimension
            cover_image = np.expand_dims(cover_image, axis=0)
            watermark_image = np.expand_dims(watermark_image, axis=0)

            # Embed watermark
            watermarked_image = model.predict([cover_image, watermark_image])

            # Apply selected attack
            attack_type = self.attack_var.get()
            attacked_image = watermarked_image[0].squeeze()
            if attack_type == "noise":
                attacked_image = add_noise(attacked_image)
            elif attack_type == "crop":
                attacked_image = crop_image(attacked_image)
            elif attack_type == "rotate":
                attacked_image = rotate_image(attacked_image)
            elif attack_type == "resize":
                attacked_image = resize_image(attacked_image)

            # Extract watermark from attacked image
            attacked_image = np.expand_dims(attacked_image, axis=0)
            attacked_image = np.expand_dims(attacked_image, axis=-1)
            extracted_watermark = model.predict([attacked_image, cover_image])

            # Calculate metrics
            psnr_cover_watermarked = psnr(cover_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
            ssim_cover_watermarked = ssim(cover_image[0].squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
            psnr_watermark_extracted = psnr(watermark_image[0].squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
            ssim_watermark_extracted = ssim(watermark_image[0].squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
            nc_watermark_extracted = calculate_nc(watermark_image[0].squeeze(), extracted_watermark[0].squeeze())

            # Display results
            result_message = (
                f"PSNR (Cover Image vs. Watermarked Image): {psnr_cover_watermarked:.4f} dB\n"
                f"SSIM (Cover Image vs. Watermarked Image): {ssim_cover_watermarked:.4f}\n"
                f"PSNR (Watermark Image vs. Extracted Watermark): {psnr_watermark_extracted:.4f} dB\n"
                f"SSIM (Watermark Image vs. Extracted Watermark): {ssim_watermark_extracted:.4f}\n"
                f"NC (Watermark Image vs. Extracted Watermark): {nc_watermark_extracted:.4f}"
            )
            messagebox.showinfo("Results", result_message)
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Run the GUI
if __name__ == "__main__":
    root = tk.Tk()
    app = WatermarkApp(root)
    root.mainloop()