import os
import cv2

DATASET_DIR = "data"
TARGET_SIZE = (224, 224)  # For MobileNetV2

for folder in ["with_mask", "without_mask"]:
    folder_path = os.path.join(DATASET_DIR, folder)
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Skip very small images
        h, w = img.shape[:2]
        if h < 50 or w < 50:
            print(f"Skipped small image: {img_name}")
            continue

        # Resize
        img_resized = cv2.resize(img, TARGET_SIZE)
        cv2.imwrite(img_path, img_resized)

print("✅ All images resized to 224x224")
