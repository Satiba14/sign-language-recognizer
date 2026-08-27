"""
Sign Language Live Inference Script
---------------------------------------
Loads the trained CNN (best_model.keras) and runs real-time predictions
on your webcam feed. MediaPipe is used only to detect and crop the hand
region (same as data_collection/collect_data.py) - the actual letter
prediction comes entirely from your trained CNN.

Controls:
    - Press ESC to quit

Usage:
    python inference.py --model_path models/best_model.keras --labels_path models/class_names.json
"""

import argparse
import json
import os

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

IMG_SIZE = 128
CROP_PADDING = 30
CONFIDENCE_THRESHOLD = 0.6  # below this, show "..." instead of a guess

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def get_hand_bbox(hand_landmarks, frame_w, frame_h, padding=CROP_PADDING):
    """Same square, padded bounding box logic used during data collection -
    keeping this identical matters, since the CNN was trained on crops
    produced this exact way. A mismatched crop style would confuse it."""
    xs = [lm.x * frame_w for lm in hand_landmarks.landmark]
    ys = [lm.y * frame_h for lm in hand_landmarks.landmark]

    x_min, x_max = max(int(min(xs)) - padding, 0), min(int(max(xs)) + padding, frame_w)
    y_min, y_max = max(int(min(ys)) - padding, 0), min(int(max(ys)) + padding, frame_h)

    box_w, box_h = x_max - x_min, y_max - y_min
    side = max(box_w, box_h)
    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
    x_min = max(cx - side // 2, 0)
    y_min = max(cy - side // 2, 0)
    x_max = min(x_min + side, frame_w)
    y_max = min(y_min + side, frame_h)

    return x_min, y_min, x_max, y_max


def preprocess_crop(frame, bbox):
    """Crop, resize, and add the batch dimension the model expects.
    Note: no manual /255 here - the model itself has a Rescaling layer
    built in (see training/train.py), so raw 0-255 pixel values go in."""
    x_min, y_min, x_max, y_max = bbox
    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)  # model trained on RGB via image_dataset_from_directory
    batch = np.expand_dims(crop, axis=0).astype("float32")
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/best_model.keras")
    parser.add_argument("--labels_path", type=str, default="models/class_names.json")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Model not found at {args.model_path}")
        return
    if not os.path.exists(args.labels_path):
        print(f"class_names.json not found at {args.labels_path}")
        return

    print("Loading model...")
    model = tf.keras.models.load_model(args.model_path)
    with open(args.labels_path, "r") as f:
        class_names = json.load(f)
    print(f"Loaded {len(class_names)} classes: {class_names}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        print("Live inference running. Press ESC to quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            prediction_text = "No hand detected"

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                bbox = get_hand_bbox(hand_landmarks, frame_w, frame_h)
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

                batch = preprocess_crop(frame, bbox)
                if batch is not None:
                    preds = model.predict(batch, verbose=0)[0]
                    top_idx = int(np.argmax(preds))
                    confidence = float(preds[top_idx])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        prediction_text = f"{class_names[top_idx]} ({confidence * 100:.0f}%)"
                    else:
                        prediction_text = f"... ({class_names[top_idx]}? {confidence * 100:.0f}%)"

            cv2.putText(
                frame, prediction_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3
            )

            cv2.imshow("Sign Language Recognizer - Live", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
