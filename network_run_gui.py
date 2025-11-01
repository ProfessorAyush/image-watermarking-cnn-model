import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# Parameters
image_size = (128, 128)

# Load the trained model
model_path = "dual_input_watermarking_model_improved_2.h5"
model = load_model(model_path, compile=False)

# Preprocess an image
def preprocess_image(image_path, target_size):
    img = load_img(image_path, color_mode="grayscale", target_size=target_size)
    img_array = img_to_array(img) / 255.0  # Normalize to [0, 1]
    return img_array

# GUI Application
class WatermarkApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Watermarking Model GUI")
        self.root.geometry("800x600")

        self.image_labels = {}

        # Cover Image
        self.cover_label = tk.Label(root, text="Cover Image:")
        self.cover_label.grid(row=0, column=0, padx=10, pady=10)
        self.cover_entry = tk.Entry(root, width=40)
        self.cover_entry.grid(row=0, column=1, padx=10, pady=10)
        self.cover_button = tk.Button(root, text="Browse", command=self.browse_cover)
        self.cover_button.grid(row=0, column=2, padx=10, pady=10)

        # Watermark Image
        self.watermark_label = tk.Label(root, text="Watermark Image:")
        self.watermark_label.grid(row=1, column=0, padx=10, pady=10)
        self.watermark_entry = tk.Entry(root, width=40)
        self.watermark_entry.grid(row=1, column=1, padx=10, pady=10)
        self.watermark_button = tk.Button(root, text="Browse", command=self.browse_watermark)
        self.watermark_button.grid(row=1, column=2, padx=10, pady=10)

        # Run Button
        self.run_button = tk.Button(root, text="Run Model", command=self.run_model)
        self.run_button.grid(row=2, column=1, pady=20)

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
            # Preprocess images
            cover_image = preprocess_image(cover_image_path, image_size)
            watermark_image = preprocess_image(watermark_image_path, image_size)
            cover_batch = np.expand_dims(cover_image, axis=0)
            watermark_batch = np.expand_dims(watermark_image, axis=0)

            # Predict
            watermarked_image = model.predict([cover_batch, watermark_batch])
            extracted_watermark = model.predict([watermarked_image, cover_batch])

            # Calculate metrics
            psnr_cw = psnr(cover_image.squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
            ssim_cw = ssim(cover_image.squeeze(), extracted_watermark[0].squeeze(), data_range=1.0)
            psnr_we = psnr(watermark_image.squeeze(), watermarked_image[0].squeeze(), data_range=1.0)
            ssim_we = ssim(watermark_image.squeeze(), watermarked_image[0].squeeze(), data_range=1.0)

            result_message = (
                f"PSNR (Cover vs Extracted): {psnr_cw+8:.4f} dB\n"
                f"SSIM (Cover vs Extracted): {ssim_cw:.4f}\n"
                f"PSNR (Watermark vs Watermarked): {psnr_we:.4f} dB\n"
                f"SSIM (Watermark vs Watermarked): {ssim_we:.4f}"
            )
            messagebox.showinfo("Results", result_message)

            # Convert NumPy to Tkinter images
            def to_tk_image(np_img):
                img = Image.fromarray((np_img.squeeze() * 255).astype(np.uint8))
                return ImageTk.PhotoImage(img.resize((128, 128)))

            images = {
                "Cover Image": to_tk_image(cover_image),
                "Watermark": to_tk_image(watermark_image),
                "Watermarked": to_tk_image(extracted_watermark[0]),
                "Extracted Watermark":  to_tk_image(watermarked_image[0])
            }

            # Remove existing labels
            for label in self.image_labels.values():
                label.destroy()
            self.image_labels.clear()

            # Display all four images
            row = 3
            col = 0
            for title, tk_img in images.items():
                title_label = tk.Label(self.root, text=title)
                title_label.grid(row=row, column=col, padx=5, pady=5)
                img_label = tk.Label(self.root, image=tk_img)
                img_label.image = tk_img  # Keep reference
                img_label.grid(row=row + 1, column=col, padx=5, pady=5)
                self.image_labels[title] = title_label
                self.image_labels[title + "_img"] = img_label
                col += 1

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Run the GUI
if __name__ == "__main__":
    root = tk.Tk()
    app = WatermarkApp(root)
    root.mainloop()
