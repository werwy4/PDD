import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Main dataset path
DATASET_PATH = r"C:\Users\swath\Downloads\pdd\dataset\Indian"

IMG_SIZE = 64

images = []
labels = []

print("Loading dataset...\n")

# Read A, B, C folders
for class_name in os.listdir(DATASET_PATH):

    class_path = os.path.join(DATASET_PATH, class_name)

    # Skip non-folder
    if not os.path.isdir(class_path):
        continue

    print(f"Processing class: {class_name}")

    # Read images
    for img_name in os.listdir(class_path):

        img_path = os.path.join(class_path, img_name)

        # Read image
        img = cv2.imread(img_path)

        # Skip invalid images
        if img is None:
            continue

        # Resize
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Convert color
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalize
        img = img / 255.0

        images.append(img)
        labels.append(class_name)

# Convert to numpy
X = np.array(images, dtype=np.float32)
y = np.array(labels)

print("\nDataset Loaded Successfully")
print("Images Shape:", X.shape)
print("Labels Shape:", y.shape)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nClasses:")
for i, cls in enumerate(encoder.classes_):
    print(f"{cls} → {i}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# Save files
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)
np.save("classes.npy", encoder.classes_)

print("\n✅ Preprocessing Completed Successfully")