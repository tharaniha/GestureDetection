# actions.py
import os
import time
import pyautogui

pyautogui.FAILSAFE = False  # optional

class ActionMapper:
    """
    Maps gesture labels to desktop actions.
    Uses a simple cooldown per gesture to avoid repeating rapidly.
    """

    def __init__(self, cooldown=1.2):
        self.cooldown = cooldown
        self.last_time = {}
        os.makedirs("screenshots", exist_ok=True)

    def _cooldown_ok(self, label):
        now = time.time()
        last = self.last_time.get(label, 0)
        if now - last >= self.cooldown:
            self.last_time[label] = now
            return True
        return False

    def perform(self, label):
        """Call the action mapped to label. Returns True if action executed."""
        if not label:
            return False
        if not self._cooldown_ok(label):
            return False

        if label == "Stop":
            # Toggle play/pause (space) — works for YouTube, many media players
            pyautogui.press('space')
            print("[Action] Toggled Play/Pause (space)")

        elif label == "Peace":
            # Next slide or next item: press 'right'
            pyautogui.press('right')
            print("[Action] Next (right arrow)")

        elif label == "Fist":
            # Previous slide: press 'left'
            pyautogui.press('left')
            print("[Action] Previous (left arrow)")

        elif label == "Thumbs Up":
            # Take screenshot
            fname = f"screenshots/screen_{int(time.time())}.png"
            pyautogui.screenshot(fname)
            print(f"[Action] Screenshot saved: {fname}")

        elif label == "Thumbs Down":
            # Another action: open devnull logging
            print("[Action] Detected Thumbs Down — no action assigned")

        else:
            # unknown
            print(f"[Action] No mapping for {label}")
            return False

        return True
