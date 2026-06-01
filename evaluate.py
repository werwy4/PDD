import numpy as np
import tensorflow as tf
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns # type: ignore

# Load dataset
print("Loading test dataset...\n")

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")
classes = np.load("classes.npy", allow_pickle=True)

# Load trained model
print("Loading CNN model...\n")

model = tf.keras.models.load_model(
    "models/final_model.h5"
)

# Prediction timing
start = time.time()

predictions = model.predict(X_test)

end = time.time()

# Convert probabilities → class labels
y_pred = np.argmax(predictions, axis=1)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average='macro'
)

recall = recall_score(
    y_test,
    y_pred,
    average='macro'
)

f1 = f1_score(
    y_test,
    y_pred,
    average='macro'
)

response_time = (
    (end - start) * 1000
) / len(X_test)

# Print results
print("\n" + "="*50)

print(f"Accuracy      : {accuracy*100:.2f}%")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"Response Time : {response_time:.2f} ms")

print("="*50)

# Classification Report
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=classes
    )
)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(14,12))

sns.heatmap(
    cm,
    cmap='Blues',
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png"
)

plt.show()

print(
    "\n✅ Confusion matrix saved successfully"
)