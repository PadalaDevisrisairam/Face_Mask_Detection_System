# import the necessary packages
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Hyperparameters and Configuration ---
INIT_LR = 1e-4
EPOCHS = 20
BS = 32

DIRECTORY = "dataset"
CATEGORIES = ["with_mask", "without_mask"]

print("[INFO] Loading images...")
data = []
labels = []

# --- Corrected Image Loading Loop ---
for category in CATEGORIES:
    path = os.path.join(DIRECTORY, category)
    # Check if the path exists to avoid errors
    if not os.path.isdir(path):
        print(f"[WARNING] Directory not found: {path}. Skipping.")
        continue
    
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        
        # Use a try-except block to handle corrupted or unreadable files
        try:
            # 1. Load the image with a specific target size (resizing)
            image = load_img(img_path, target_size=(224, 224))
            
            # 2. Convert the image to a NumPy array
            image = img_to_array(image)
            
            # 3. Apply MobileNetV2's specific preprocessing
            image = preprocess_input(image)

            # 4. Append the processed image and its label to the lists
            data.append(image)
            labels.append(category)
        except Exception as e:
            print(f"[ERROR] Failed to load image {img_path}: {e}")


# --- Data Preprocessing ---
# Convert data and labels to NumPy arrays
# This is now safe because all images have been resized to the same dimensions
data = np.array(data, dtype="float32")
labels = np.array(labels)

# Perform one-hot encoding on the labels
le = LabelEncoder()
labels = le.fit_transform(labels)
labels = to_categorical(labels)

# Partition the data into training and testing splits (80% training, 20% testing)
(trainX, testX, trainY, testY) = train_test_split(data, labels,
    test_size=0.20, stratify=labels, random_state=42)

# Construct the training image generator for data augmentation
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# --- Model Building ---
# Load the MobileNetV2 network, ensuring the head FC layer sets are left off
baseModel = MobileNetV2(weights="imagenet", include_top=False,
                        input_tensor=Input(shape=(224, 224, 3)))

# Construct the head of the model that will be placed on top of the base model
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel) # 2 classes: mask vs no-mask

# Place the head FC model on top of the base model (this will become the actual model we will train)
model = Model(inputs=baseModel.input, outputs=headModel)

# Loop over all layers in the base model and freeze them so they will
# NOT be updated during the first training process
for layer in baseModel.layers:
    layer.trainable = False

# --- Model Compilation and Training ---
print("[INFO] Compiling model...")
# The 'decay' argument is deprecated. Modern Keras handles learning rate scheduling differently.
opt = Adam(learning_rate=INIT_LR)
model.compile(loss="binary_crossentropy", optimizer=opt,
              metrics=["accuracy"])

print("[INFO] Training head...")
H = model.fit(
    aug.flow(trainX, trainY, batch_size=BS),
    steps_per_epoch=len(trainX) // BS,
    validation_data=(testX, testY),
    # validation_steps is often not needed, Keras infers it
    epochs=EPOCHS
)

# --- Model Evaluation ---
print("[INFO] Evaluating network...")
predIdxs = model.predict(testX, batch_size=BS)

# For each image in the testing set, we need to find the index of the
# label with corresponding largest predicted probability
predIdxs = np.argmax(predIdxs, axis=1)

# Show a nicely formatted classification report
print(classification_report(testY.argmax(axis=1), predIdxs,
    target_names=le.classes_))

# --- Save the Model and Plot ---
print("[INFO] Saving mask detector model...")
model.save("mask_detector_model3.h5", save_format="h5")

# Plot the training loss and accuracy
N = EPOCHS
plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, N), H.history["loss"], label="train_loss")
plt.plot(np.arange(0, N), H.history["val_loss"], label="val_loss")
plt.plot(np.arange(0, N), H.history["accuracy"], label="train_acc")
plt.plot(np.arange(0, N), H.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig("training_plot.png")