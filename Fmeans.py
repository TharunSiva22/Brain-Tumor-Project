import cv2
import numpy as np
import skfuzzy as fuzz
import os

# Input/output folders
input_folder = "processed_brain_images"   # contains median filtered + histogram equalized images
output_folder = "clustered_brain_images_fcm"
os.makedirs(output_folder, exist_ok=True)

# Number of clusters (λ1 in the paper, e.g., 5)
n_clusters = 5  

for filename in os.listdir(input_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Skipping {filename}, cannot read image")
            continue

        # Flatten image to 1D array
        pixels = img.reshape(-1, 1).astype(np.float64)

        # Run Fuzzy C-Means clustering
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data=pixels.T,           # Transposed shape (features, samples)
            c=n_clusters,            # number of clusters
            m=2.0,                   # fuzziness parameter
            error=0.005,             # convergence criterion
            maxiter=1000,            # max iterations
            init=None,               # initial centers
            seed=42
        )

        # Hard clustering: assign pixel to the cluster with highest membership
        cluster_labels = np.argmax(u, axis=0)
        clustered_img = cluster_labels.reshape(img.shape)

        # Map clusters to intensity range (0–255)
        clustered_img = np.uint8(255 * (clustered_img / (n_clusters - 1)))

        # Save clustered image
        save_path = os.path.join(output_folder, filename)
        cv2.imwrite(save_path, clustered_img)

        print(f"FCM clustered and saved: {save_path}")

print("✅ All images clustered using FCM successfully!")
