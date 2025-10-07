# gesture_detector.py
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

class GestureDetector:
    """
    Uses MediaPipe Hands to extract landmarks and a rule-based classifier
    to detect several gestures: Thumbs Up/Down, Stop (open palm), Peace, Fist.
    """

    FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
    FINGER_PIPS =  [3, 6, 10, 14, 18] # for comparisons

    def __init__(self,
                 static_image_mode=False,
                 max_num_hands=1,
                 min_detection_confidence=0.6,
                 min_tracking_confidence=0.5):
        self.hands = mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def process(self, image_rgb):
        """
        image_rgb: an RGB image (numpy array)
        returns: list of dicts with keys: 'landmarks' (21 x (x,y,z)),
                 'handedness' ('Left'/'Right'), 'annotation' (mediapipe object)
        """
        res = self.hands.process(image_rgb)
        outputs = []
        if not res.multi_hand_landmarks:
            return outputs
        for hand_landmarks, hand_handedness in zip(res.multi_hand_landmarks, res.multi_handedness):
            lm = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
            handedness = hand_handedness.classification[0].label  # 'Left' or 'Right'
            outputs.append({
                'landmarks': lm,
                'handedness': handedness,
                'mp_landmarks': hand_landmarks
            })
        return outputs

    def annotate(self, image, mp_landmarks):
        mp_drawing.draw_landmarks(image, mp_landmarks, mp_hands.HAND_CONNECTIONS)

    def landmark_list_to_flat(self, landmarks):
        """Return flattened [x1,y1,x2,y2,...]"""
        return np.array([(x, y) for (x, y, z) in landmarks]).flatten()

    def finger_states(self, landmarks, handedness):
        """
        Determine if each finger is 'open' (extended) or 'closed'.
        Returns dict: {'thumb':bool, 'index':bool, 'middle':bool, 'ring':bool, 'pinky':bool}
        NOTE: heuristic-based; works well for upright/front-facing hands.
        """
        states = {}
        # For index, middle, ring, pinky: tip.y < pip.y means finger up (smaller y => higher on image)
        idxs = {'index': (8,6), 'middle': (12,10), 'ring': (16,14), 'pinky': (20,18)}
        for name, (tip, pip) in idxs.items():
            states[name] = landmarks[tip][1] < landmarks[pip][1]  # True if finger is up

        # Thumb: horizontal check depending on handedness
        # If Right hand: thumb extended means tip.x > ip.x (to the right)
        # If Left hand: tip.x < ip.x
        thumb_tip_x = landmarks[4][0]
        thumb_ip_x = landmarks[3][0]
        if handedness == 'Right':
            states['thumb'] = thumb_tip_x > thumb_ip_x
        else:
            states['thumb'] = thumb_tip_x < thumb_ip_x

        return states

    def classify_gesture(self, landmarks, handedness):
        """
        Return gesture label with simple heuristics:
        - "Stop" : all five fingers extended
        - "Peace": index & middle extended, others closed
        - "Thumbs Up": only thumb extended and its tip is above wrist
        - "Thumbs Down": only thumb extended and its tip is below wrist
        - "Fist": no fingers extended
        - None: unknown / unhandled
        """
        states = self.finger_states(landmarks, handedness)
        thumb = states['thumb']
        index = states['index']
        middle = states['middle']
        ring = states['ring']
        pinky = states['pinky']
        wrist_y = landmarks[0][1]
        thumb_tip_y = landmarks[4][1]

        # Stop: all fingers up
        if thumb and index and middle and ring and pinky:
            return "Stop", states

        # Peace: index + middle up, ring+pinky down (thumb can be either)
        if index and middle and (not ring) and (not pinky):
            return "Peace", states

        # Fist: none up
        if not thumb and not index and not middle and not ring and not pinky:
            return "Fist", states

        # Thumb only: distinguish up/down using vertical relation to wrist
        if thumb and (not index) and (not middle) and (not ring) and (not pinky):
            if thumb_tip_y < wrist_y:
                return "Thumbs Up", states
            else:
                return "Thumbs Down", states

        return None, states
