import os
import cv2

DATASET_DIR = "data"
MIN_IMG_SIZE = 50

# A counter for the deleted images
delete_counter = 0

print("Starting the process of deleting small images...")

# Iterate through the main category folders ("with_mask", "without_mask")
for folder in ["with_mask", "without_mask"]:
    folder_path = os.path.join(DATASET_DIR, folder)

    # Check if the folder exists
    if not os.path.isdir(folder_path):
        print(f"Warning: Folder not found, skipping: {folder_path}")
        continue

    print(f"--- Processing folder: {folder_path} ---")

    # Iterate over each image in the folder
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        # Ensure it's a file before processing
        if not os.path.isfile(img_path):
            continue

        try:
            # Read the image to check its dimensions
            img = cv2.imread(img_path)

            # Check if the image was loaded successfully
            if img is None:
                print(f"Could not read image, it might be corrupted: {img_name}")
                continue

            # Get the height and width of the image
            h, w = img.shape[:2]

            # Check if either the height or width is less than the minimum size
            if h < MIN_IMG_SIZE or w < MIN_IMG_SIZE:
                print(f"Deleting small image: {img_name} (Dimensions: {w}x{h})")
                
                # Use os.remove() to delete the file
                os.remove(img_path)
                delete_counter += 1

        except Exception as e:
            print(f"An error occurred while processing {img_name}: {e}")

print(f"\n✅ Finished. A total of {delete_counter} small images were deleted.")