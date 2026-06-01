import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import ( # type: ignore
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
import matplotlib.pyplot as plt
import os

# Load dataset
print("Loading dataset...\n")

X_train = np.load("X_train.npy")
X_test  = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test  = np.load("y_test.npy")
classes = np.load("classes.npy", allow_pickle=True)

num_classes = len(classes)

print("Train Shape:", X_train.shape)
print("Test Shape :", X_test.shape)
print("Classes    :", num_classes, "→", list(classes))

# One-hot encoding
y_train = to_categorical(y_train, num_classes)
y_test  = to_categorical(y_test,  num_classes)

# CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Create models folder
os.makedirs("models", exist_ok=True)

# Callbacks
checkpoint = ModelCheckpoint(
    "models/sign_language_cnn.h5",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

# Train
print("\n🚀 Training Started...\n")

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=32,
    callbacks=[checkpoint, early_stop]
)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {accuracy*100:.2f}%")

# Save final model
model.save("models/final_model.h5")

# Save accuracy graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.savefig("models/accuracy.png")
plt.show()

# ── Clear summary of all saved files ─────────────────────────────────────────
print("\n" + "="*50)
print("✅ models/sign_language_cnn.h5  ← best model (used by api.py)")
print("✅ models/final_model.h5        ← last epoch model")
print("✅ models/accuracy.png          ← training graph")
print("="*50)
print(f"\n🎯 Best model saved at: models/sign_language_cnn.h5")
print(f"   Classes : {list(classes)}")
print(f"   Total   : {num_classes} classes")
print(f"   Accuracy: {accuracy*100:.2f}%")
print("\n▶  Now run: python api.py")