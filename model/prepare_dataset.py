import os
import cv2
import xml.etree.ElementTree as ET

# Paths
ANNOTATIONS_DIR = "annotations"
IMAGES_DIR = "images"
OUTPUT_DIR = "dataset"

# Classes
CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]

# Create output directories
for cls in CLASSES:
    cls_path = os.path.join(OUTPUT_DIR, cls)
    os.makedirs(cls_path, exist_ok=True)

# Process each annotation file
for xml_file in os.listdir(ANNOTATIONS_DIR):
    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(ANNOTATIONS_DIR, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_filename = root.find("filename").text
    image_path = os.path.join(IMAGES_DIR, image_filename)

    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        continue

    # Process each object (face) in the XML
    for idx, obj in enumerate(root.findall("object")):
        label = obj.find("name").text
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        # Crop face
        face = image[ymin:ymax, xmin:xmax]
        face = cv2.resize(face, (224, 224))

        # Save cropped face
        output_filename = f"{os.path.splitext(image_filename)[0]}_{idx}.png"
        output_path = os.path.join(OUTPUT_DIR, label, output_filename)
        cv2.imwrite(output_path, face)

    print(f"Processed {image_filename}")

print("✅ Dataset preparation complete!")
