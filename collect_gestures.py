# collect_gestures.py
import cv2
import pandas as pd
import os
import time
from gesture_detector import GestureDetector

detector = GestureDetector(min_detection_confidence=0.6)
cap = cv2.VideoCapture(0)
data = []
labels = []

print("Collection keys: 1=ThumbsUp, 2=Stop, 3=Peace, 4=Fist, q=quit")
mapping = {'1': 'Thumbs Up', '2': 'Stop', '3': 'Peace', '4': 'Fist'}

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hands = detector.process(rgb)
    if hands:
        hand = hands[0]
        detector.annotate(frame, hand['mp_landmarks'])
        flat = detector.landmark_list_to_flat(hand['landmarks'])
        cv2.putText(frame, "Hand detected - press key to label", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Collect gestures", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    elif chr(k) in mapping and hands:
        label = mapping[chr(k)]
        data.append(flat)
        labels.append(label)
        print(f"Saved sample for {label} (total {len(labels)})")
        time.sleep(0.3)

cap.release()
cv2.destroyAllWindows()

if len(labels) > 0:
    df = pd.DataFrame([list(row) + [lab] for row, lab in zip(data, labels)])
    os.makedirs("data", exist_ok=True)
    path = f"data/gesture_data_{int(time.time())}.csv"
    df.to_csv(path, index=False)
    print("Saved dataset to", path)
else:
    print("No data collected.")
