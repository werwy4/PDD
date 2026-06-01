import numpy as np
import tensorflow as tf
import cv2
import base64
import time
from collections import Counter
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL + CLASSES
# ─────────────────────────────────────────────────────────────
print("\nLoading CNN model...\n")

MODEL_PATH = "models/sign_language_cnn.h5"

model = tf.keras.models.load_model(MODEL_PATH)

classes = np.load("classes.npy", allow_pickle=True)

IMG_SIZE = 64

print(f"✅ Model Loaded Successfully")
print(f"📁 Model Path: {MODEL_PATH}")
print(f"✅ Total Classes: {len(classes)}")
print(f"✅ Classes: {list(classes)}")


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess_image(base64_string):

    # Decode base64
    image_data = base64.b64decode(base64_string)

    # Convert to numpy array
    np_arr = np.frombuffer(image_data, np.uint8)

    # Decode image
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image")

    # Flip image horizontally
    img = cv2.flip(img, 1)

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Blur slightly to reduce noise
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # Normalize
    img = img.astype(np.float32) / 255.0

    # Expand dimensions
    img = np.expand_dims(img, axis=0)

    return img


# ─────────────────────────────────────────────────────────────
# HOME
# ─────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "SignSense API Running"
    })


# ─────────────────────────────────────────────────────────────
# HEALTH
# ─────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "classes": classes.tolist(),
        "total_classes": len(classes)
    })


# ─────────────────────────────────────────────────────────────
# GET CLASSES
# ─────────────────────────────────────────────────────────────
@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify({
        "classes": classes.tolist(),
        "total_classes": len(classes)
    })


# ─────────────────────────────────────────────────────────────
# SINGLE FRAME PREDICTION
# ─────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.json

        if "image" not in data:
            return jsonify({
                "error": "No image provided"
            }), 400

        # Preprocess image
        img = preprocess_image(data["image"])

        # Predict
        start = time.time()

        prediction = model.predict(img, verbose=0)

        elapsed = (time.time() - start) * 1000

        predicted_index = int(np.argmax(prediction))

        confidence = float(np.max(prediction))

        label = str(classes[predicted_index])

        # LOW CONFIDENCE FILTER
        if confidence < 0.70:
            label = "Unknown"

        print(
            f"[Predict] {label} | "
            f"{confidence*100:.1f}% | "
            f"{elapsed:.0f}ms"
        )

        return jsonify({
            "gesture": label,
            "prediction": label,
            "confidence": round(confidence, 4),
            "response_time_ms": round(elapsed, 2)
        })

    except Exception as e:

        print(f"[ERROR] {e}")

        return jsonify({
            "error": str(e)
        }), 500


# ─────────────────────────────────────────────────────────────
# SESSION PREDICTION
# MULTIPLE FRAMES → BEST RESULT
# ─────────────────────────────────────────────────────────────
@app.route("/predict_session", methods=["POST"])
def predict_session():

    try:

        data = request.json

        if "frames" not in data:
            return jsonify({
                "error": "No frames provided"
            }), 400

        frames = data["frames"]

        predictions_list = []

        for frame_b64 in frames:

            try:

                img = preprocess_image(frame_b64)

                pred = model.predict(img, verbose=0)

                confidence = float(np.max(pred))

                predicted_index = int(np.argmax(pred))

                label = str(classes[predicted_index])

                # Only keep strong predictions
                if confidence >= 0.75:
                    predictions_list.append(label)

            except:
                continue

        # No confident frames
        if len(predictions_list) == 0:

            return jsonify({
                "gesture": "Unknown",
                "confidence": 0.0,
                "frames_analyzed": len(frames)
            })

        # Most common prediction
        final_prediction = Counter(
            predictions_list
        ).most_common(1)[0][0]

        confidence_score = (
            predictions_list.count(final_prediction)
            / len(predictions_list)
        )

        print(
            f"[SESSION] {final_prediction} | "
            f"{confidence_score*100:.1f}%"
        )

        return jsonify({
            "gesture": final_prediction,
            "prediction": final_prediction,
            "confidence": round(confidence_score, 4),
            "frames_analyzed": len(frames),
            "confident_frames": len(predictions_list)
        })

    except Exception as e:

        print(f"[SESSION ERROR] {e}")

        return jsonify({
            "error": str(e)
        }), 500


# ─────────────────────────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("\n🚀 SignSense Flask Server Starting...\n")

    print("Health:")
    print("http://localhost:5000/health\n")

    print("Android Emulator:")
    print("http://10.0.2.2:5000\n")

    print("Real Device:")
    print("http://<YOUR-PC-IP>:5000\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )