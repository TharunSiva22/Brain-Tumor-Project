import os
import cv2
import numpy as np

# Input and output folder paths
input_folder = "input_brain_images"     # replace with your folder path
output_folder = "processed_brain_images"

# Create output folder if not exists
os.makedirs(output_folder, exist_ok=True)

# Loop through all files in input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
        # Read image in grayscale
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Skipping {filename}, unable to read.")
            continue

        # Apply median filtering
        median_filtered = cv2.medianBlur(img, 5)

        # Apply histogram equalization
        hist_eq = cv2.equalizeHist(median_filtered)

        # Save processed image
        save_path = os.path.join(output_folder, filename)
        cv2.imwrite(save_path, hist_eq)

        print(f"Processed and saved: {save_path}")

print("✅ All images processed successfully!")
