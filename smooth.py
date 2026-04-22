# ============================================================
# EMD-Based Smooth Component Detection (Before FCM)
# ============================================================

import os
import cv2
import numpy as np
from PyEMD import EMD
from tqdm import tqdm

# ==============================
# PATHS
# ==============================
INPUT_DIR = "E:\\PROJECT BRAIN\\Cluster\\processed_brain_images"
OUTPUT_DIR = "E:\\PROJECT BRAIN\\Cluster\\emd_smooth_images"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# EMD FUNCTION
# ==============================
def emd_smooth_component(image):

    # Convert to 1D signal for EMD
    flat_signal = image.flatten()

    emd = EMD()
    imfs = emd(flat_signal)

    # If multiple IMFs exist
    if imfs.shape[0] > 1:
        # Use last IMF (trend component)
        smooth = imfs[-1]
    else:
        smooth = imfs[0]

    # Reshape back to image
    smooth_img = smooth.reshape(image.shape)

    # Normalize to 0-255
    smooth_img = cv2.normalize(
        smooth_img, None, 0, 255, cv2.NORM_MINMAX
    )

    return smooth_img.astype(np.uint8)

# ==============================
# PROCESS ALL IMAGES
# ==============================
print("🔵 Running EMD Smooth Component Extraction...")

for img_name in tqdm(os.listdir(INPUT_DIR)):
    img_path = os.path.join(INPUT_DIR, img_name)

    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        continue

    smooth_img = emd_smooth_component(image)

    cv2.imwrite(os.path.join(OUTPUT_DIR, img_name), smooth_img)

print("✅ EMD Smooth Component Images Saved Successfully!")