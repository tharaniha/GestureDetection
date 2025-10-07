# app.py
import cv2
import time
import argparse
import joblib
import numpy as np
from gesture_detector import GestureDetector
from actions import ActionMapper

parser = argparse.ArgumentParser()
parser.add_argument("--use-ml", action="store_true",
                    help="If set and model file 'gesture_model.joblib' exists, use ML classifier trained on landmarks.")
args = parser.parse_args()

detector = GestureDetector(min_detection_confidence=0.6)
actions = ActionMapper(cooldown=1.0)

# optional ML model
clf = None
if args.use_ml:
    try:
        clf = joblib.load("gesture_model.joblib")
        print("Loaded ML model 'gesture_model.joblib' — using ML classification.")
    except Exception as e:
        clf = None
        print("ML model not found or failed to load. Falling back to rule-based detection.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera index or permissions.")

prev_label = None
label_last_shown_time = 0
LABEL_DISPLAY_DURATION = 1.0  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)  # mirror view
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hands = detector.process(rgb)

    display_label = None
    if hands:
        hand = hands[0]
        lm = hand['landmarks']
        handedness = hand['handedness']
        # annotate landmarks
        detector.annotate(frame, hand['mp_landmarks'])

        if clf is not None:
            # use ML: flatten landmarks -> classifier
            X = detector.landmark_list_to_flat(lm).reshape(1, -1)
            try:
                pred = clf.predict(X)[0]
                display_label = pred
            except Exception as e:
                display_label = None
        else:
            # rule-based
            label, states = detector.classify_gesture(lm, handedness)
            display_label = label

        # perform action if label found
        if display_label:
            executed = actions.perform(display_label)
            if executed:
                label_last_shown_time = time.time()
            prev_label = display_label

    # overlay label if any
    if display_label:
        cv2.putText(frame, f"Gesture: {display_label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2, cv2.LINE_AA)
    elif prev_label and (time.time() - label_last_shown_time) < LABEL_DISPLAY_DURATION:
        # show last label briefly
        cv2.putText(frame, f"Gesture: {prev_label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2, cv2.LINE_AA)

    cv2.imshow("Gesture Recognition (q to quit)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
