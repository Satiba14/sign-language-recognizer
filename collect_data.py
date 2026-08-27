import cv2
import mediapipe as mp
import os
import time
import string

# ---- Config ----
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
CROP_SIZE = 128          # final saved image size (square)
CROP_PADDING = 30        # extra pixels around the detected hand bounding box
VALID_LABELS = [c for c in string.ascii_lowercase if c not in ("j", "z")]
AUTO_CAPTURE_INTERVAL = 0.15  # seconds between auto-captures

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def get_hand_bbox(hand_landmarks, frame_w, frame_h, padding=CROP_PADDING):
    """Convert normalized landmarks to a padded pixel bounding box."""
    xs = [lm.x * frame_w for lm in hand_landmarks.landmark]
    ys = [lm.y * frame_h for lm in hand_landmarks.landmark]

    x_min, x_max = max(int(min(xs)) - padding, 0), min(int(max(xs)) + padding, frame_w)
    y_min, y_max = max(int(min(ys)) - padding, 0), min(int(max(ys)) + padding, frame_h)

    # Make the box square so the resize to CROP_SIZE doesn't distort the hand
    box_w, box_h = x_max - x_min, y_max - y_min
    side = max(box_w, box_h)
    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
    x_min = max(cx - side // 2, 0)
    y_min = max(cy - side // 2, 0)
    x_max = min(x_min + side, frame_w)
    y_max = min(y_min + side, frame_h)

    return x_min, y_min, x_max, y_max


def save_crop(frame, bbox, label):
    x_min, y_min, x_max, y_max = bbox
    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return False

    crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
    label_dir = os.path.join(OUTPUT_DIR, label.upper())
    os.makedirs(label_dir, exist_ok=True)

    filename = f"{int(time.time() * 1000)}.jpg"
    cv2.imwrite(os.path.join(label_dir, filename), crop)
    return True


def count_existing(label):
    label_dir = os.path.join(OUTPUT_DIR, label.upper())
    if not os.path.isdir(label_dir):
        return 0
    return len([f for f in os.listdir(label_dir) if f.endswith(".jpg")])


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    current_label = None
    auto_capture = False
    last_auto_capture_time = 0

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        print("Sign Language Data Collector")
        print("Press a letter key (a-y, no j/z) to select a label.")
        print("SPACE = capture one frame | TAB = toggle auto-capture | ESC = quit\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            bbox = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                bbox = get_hand_bbox(hand_landmarks, frame_w, frame_h)
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

            # Auto-capture
            if auto_capture and bbox is not None and current_label is not None:
                now = time.time()
                if now - last_auto_capture_time >= AUTO_CAPTURE_INTERVAL:
                    if save_crop(frame, bbox, current_label):
                        last_auto_capture_time = now

            # HUD text
            label_text = f"Label: {current_label.upper()}" if current_label else "Label: (none - press a letter)"
            count_text = f"Saved: {count_existing(current_label)}" if current_label else ""
            auto_text = "AUTO-CAPTURE ON" if auto_capture else ""

            cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, count_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if auto_text:
                cv2.putText(frame, auto_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord(" "):
                if bbox is not None and current_label is not None:
                    save_crop(frame, bbox, current_label)
                else:
                    print("No hand detected or no label selected.")
            elif key == 9:  # TAB
                auto_capture = not auto_capture
            elif 97 <= key <= 122 and chr(key) in VALID_LABELS:
                current_label = chr(key)
                auto_capture = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()