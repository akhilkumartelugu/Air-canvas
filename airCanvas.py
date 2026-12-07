"""
Air Canvas - draw in the air with your finger and control slides with gestures.

Install:  pip install opencv-python mediapipe numpy pyautogui
Run:      python airCanvas.py
          python airCanvas.py --slides
          python airCanvas.py --camera 1

Draw mode
    point (index finger)        draw
    peace (index + middle)      hover over the toolbar to pick a button
    three fingers               eraser
    open palm (hold 1.5s)       clear canvas
    thumbs up (hold 1s)         save drawing
    rock (hold 0.8s)            undo

Slide mode
    palm swipe left / right     next / previous slide
    thumbs up (hold)            start slideshow (F5)
    peace (hold)                black screen (B)
    rock (hold)                 end slideshow (Esc)

Keys: M mode, C clear, U undo, S save, G glow, B dim, H help,
      F fullscreen, + / - brush size, Q or Esc quit
"""

import argparse
import math
import os
import random
import time
import urllib.request
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    import pyautogui
    pyautogui.PAUSE = 0
except ImportError:
    pyautogui = None


# ---------------- settings ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
SAVE_DIR = os.path.join(BASE_DIR, "drawings")
WINDOW = "Air Canvas"
FONT = cv2.FONT_HERSHEY_SIMPLEX

TOOLBAR_H = 90
BRUSH_SIZES = [4, 8, 14]
SIZE_NAMES = ["S", "M", "L"]
ERASER_SIZE = 60
DIM_LEVEL = 0.55
UNDO_LIMIT = 20
MAX_PARTICLES = 90

# finger detection / smoothing
EXTEND_RATIO = 1.15
VOTE_WINDOW = 5
VOTE_NEEDED = 3
SMOOTH_MIN = 0.25
SMOOTH_MAX = 0.90
SMOOTH_SPEED = 120.0
MAX_JUMP = 220

# how long to hover / hold (seconds)
DWELL_FAST = 0.25
DWELL_SLOW = 0.60
DRAW_HOLDS = {"palm": 1.5, "thumbs_up": 1.0, "rock": 0.8}
SLIDE_HOLDS = {"thumbs_up": 1.0, "peace": 1.0, "rock": 1.2}
DRAW_HOLD_TEXT = {"palm": "CLEAR", "thumbs_up": "SAVE", "rock": "UNDO"}
SLIDE_HOLD_TEXT = {"thumbs_up": "START SHOW", "peace": "BLACK SCREEN", "rock": "END SHOW"}

# swipe detection
SWIPE_TIME = 0.45
SWIPE_DIST = 0.30
SWIPE_COOLDOWN = 1.1
KEY_NEXT = "right"
KEY_PREV = "left"

# colours (BGR)
CYAN = (255, 255, 0)
GREEN = (120, 255, 0)
PINK = (200, 60, 255)
YELLOW = (0, 235, 255)

# (label, kind, value)
BUTTONS = [
    ("Cyan", "color", CYAN),
    ("Green", "color", GREEN),
    ("Pink", "color", PINK),
    ("Yellow", "color", YELLOW),
    ("Rainbow", "color", "rainbow"),
    ("Eraser", "eraser", None),
    ("Size", "size", None),
    ("Glow", "glow", None),
    ("Undo", "undo", None),
    ("Clear", "clear", None),
    ("Save", "save", None),
]

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]
CURSOR_POINT = {"point": 8, "peace": 8, "three": 12}   # everything else uses 9

HAND_LINES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

DRAW_LABELS = {
    "point": "DRAWING", "peace": "SELECT TOOL", "three": "ERASER",
    "palm": "PALM - hold to CLEAR", "thumbs_up": "THUMBS UP - hold to SAVE",
    "rock": "ROCK - hold to UNDO", "idle": "PEN UP", "none": "NO HAND",
}
SLIDE_LABELS = {
    "palm": "SWIPE TO CHANGE SLIDE", "thumbs_up": "THUMBS UP - hold to START",
    "peace": "PEACE - hold for BLACK SCREEN", "rock": "ROCK - hold to END SHOW",
    "point": "IDLE", "three": "IDLE", "idle": "IDLE", "none": "NO HAND",
}
DRAW_HELP = [
    "POINT          draw",
    "PEACE          pick tool (hover on toolbar)",
    "THREE FINGERS  eraser",
    "PALM hold      clear canvas",
    "THUMBS UP hold save drawing",
    "ROCK hold      undo",
    "Keys: M mode  U undo  G glow  B dim  H help  F full  Q quit",
]
SLIDE_HELP = [
    "PALM swipe     next / previous slide",
    "THUMBS UP hold start slideshow (F5)",
    "PEACE hold     black screen (B)",
    "ROCK hold      end slideshow (Esc)",
    "Keys: M mode  H help  F full  Q quit",
]


# ---------------- small helper functions ----------------
def download_model():
    if os.path.exists(MODEL_PATH):
        return True
    print("Downloading hand model (about 8 MB), only needed once...")
    tmp = MODEL_PATH + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, MODEL_PATH)
        print("Saved model to", MODEL_PATH)
        return True
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print("Could not download the model:", e)
        print("Download it yourself and save it next to this script as")
        print("'hand_landmarker.task':")
        print(MODEL_URL)
        return False


def rainbow(t):
    hsv = np.uint8([[[int(t * 90) % 180, 255, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def dist(lm, a, b, w, h):
    # distance in pixels, so the wide frame doesn't distort it
    return math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h)


def get_fingers(lm, w, h):
    # a finger counts as up if its tip is farther from the wrist than its middle joint
    up = []
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        up.append(dist(lm, tip, 0, w, h) > dist(lm, pip, 0, w, h) * EXTEND_RATIO)
    thumb_out = dist(lm, 4, 17, w, h) > dist(lm, 3, 17, w, h) * 1.15
    thumb_up = thumb_out and lm[4].y < lm[3].y < lm[2].y and lm[4].y < lm[5].y
    return up, thumb_up


def get_gesture(up, thumb_up):
    index, middle, ring, pinky = up
    if thumb_up and not any(up):
        return "thumbs_up"
    if index and middle and ring and pinky:
        return "palm"
    if index and middle and ring:
        return "three"
    if index and middle and not ring and not pinky:
        return "peace"
    if index and pinky and not middle and not ring:
        return "rock"
    if index and not middle and not ring and not pinky:
        return "point"
    return "idle"


def smooth(prev, new):
    # slow hand = more smoothing, fast hand = less lag
    if prev is None:
        return new
    speed = float(np.linalg.norm(new - prev))
    alpha = min(SMOOTH_MAX, SMOOTH_MIN + speed / SMOOTH_SPEED)
    return prev + (new - prev) * alpha


def button_index(x, width):
    if x < 0:
        return None
    bw = width // len(BUTTONS)
    return min(int(x // bw), len(BUTTONS) - 1)


def dwell_time(kind):
    if kind in ("color", "eraser"):
        return DWELL_FAST
    return DWELL_SLOW


def send_key(key, msgs, text):
    if pyautogui is None:
        msgs.show("pyautogui not installed", 2.5, (0, 0, 255))
        return
    try:
        pyautogui.press(key)
        if text:
            msgs.show(text)
    except Exception as e:
        msgs.show("Key press failed: " + str(e), 2.5, (0, 0, 255))


# ---------------- classes ----------------
class GestureVoter:
    """Takes a majority vote over the last few frames so a single bad frame doesn't matter."""

    def __init__(self):
        self.frames = deque(maxlen=VOTE_WINDOW)
        self.current = "none"

    def update(self, gesture):
        if gesture == "none":
            self.frames.clear()
            self.current = "none"
            return self.current
        self.frames.append(gesture)
        best, count = Counter(self.frames).most_common(1)[0]
        if count >= VOTE_NEEDED:
            self.current = best
        return self.current


class HoldTimer:
    """Triggers once after a gesture is held long enough. Release to trigger again."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.gesture = None
        self.start = 0.0
        self.done = False

    def update(self, gesture, now, durations):
        if gesture not in durations:
            self.reset()
            return 0.0, False
        if gesture != self.gesture:
            self.gesture = gesture
            self.start = now
            self.done = False
        if self.done:
            return 1.0, False
        progress = min((now - self.start) / durations[gesture], 1.0)
        if progress >= 1.0:
            self.done = True
            return 1.0, True
        return progress, False


class Board:
    """Drawing layer (black pixels are see-through) with undo history."""

    def __init__(self, w, h):
        self.img = np.zeros((h, w, 3), dtype=np.uint8)
        self.history = deque(maxlen=UNDO_LIMIT)

    def snapshot(self):
        self.history.append(self.img.copy())

    def undo(self):
        if not self.history:
            return False
        self.img = self.history.pop()
        return True

    def clear(self):
        self.snapshot()
        self.img[:] = 0

    def save(self, glow):
        os.makedirs(SAVE_DIR, exist_ok=True)
        art = render(np.zeros_like(self.img), self.img, glow, False)
        name = "drawing_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".png"
        path = os.path.join(SAVE_DIR, name)
        cv2.imwrite(path, art)
        return path


class Settings:
    def __init__(self, slide_mode):
        self.slide_mode = slide_mode
        self.colour_idx = 0
        self.eraser_on = False
        self.size_idx = 1
        self.glow = True
        self.dim = True
        self.show_help = True
        self.fullscreen = False

    def pen_colour(self, t):
        value = BUTTONS[self.colour_idx][2]
        if value == "rainbow":
            return rainbow(t)
        return value


class Messages:
    def __init__(self):
        self.text = ""
        self.until = 0.0
        self.colour = (0, 255, 255)
        self.big_text = ""
        self.big_until = 0.0

    def show(self, text, secs=1.8, colour=(0, 255, 255)):
        self.text = text
        self.until = time.time() + secs
        self.colour = colour

    def big(self, text, secs=0.7):
        self.big_text = text
        self.big_until = time.time() + secs


# ---------------- drawing on screen ----------------
def put_text(img, text, pos, scale=0.6, colour=(255, 255, 255), thick=1):
    cv2.putText(img, text, pos, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, FONT, scale, colour, thick, cv2.LINE_AA)


def text_width(text, scale=0.6, thick=1):
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


def dark_box(img, x1, y1, x2, y2, alpha=0.55):
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, np.zeros_like(roi), alpha, 0)


def progress_ring(img, centre, radius, progress, colour):
    cv2.circle(img, centre, radius, (70, 70, 70), 5, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(img, centre, (radius, radius), -90, 0, 360 * progress,
                    colour, 5, cv2.LINE_AA)


def render(frame, canvas, glow, dim):
    """Camera frame with the neon strokes on top."""
    h, w = frame.shape[:2]
    out = cv2.convertScaleAbs(frame, alpha=DIM_LEVEL) if dim else frame
    if glow:
        small = cv2.resize(canvas, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 5)
        halo = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.add(out, cv2.convertScaleAbs(halo, alpha=2.5))
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 0
    out[mask] = canvas[mask]
    return out


def draw_hand(img, lm, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_LINES:
        cv2.line(img, pts[a], pts[b], (255, 220, 0), 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        r = 5 if i in (4, 8, 12, 16, 20) else 3
        cv2.circle(img, pt, r, (255, 255, 255), -1, cv2.LINE_AA)


def draw_toolbar(img, st, hover_idx, hover_progress):
    h, w = img.shape[:2]
    bw = w // len(BUTTONS)
    img[:TOOLBAR_H] = cv2.addWeighted(img[:TOOLBAR_H], 0.3,
                                      np.full_like(img[:TOOLBAR_H], (20, 20, 20)), 0.7, 0)
    t = time.time()

    for i, (label, kind, value) in enumerate(BUTTONS):
        x1 = i * bw
        x2 = x1 + bw
        mid = (x1 + x2) // 2

        active = ((kind == "color" and i == st.colour_idx and not st.eraser_on)
                  or (kind == "eraser" and st.eraser_on)
                  or (kind == "glow" and st.glow))

        if kind == "color":
            colour = rainbow(t) if value == "rainbow" else value
            cv2.circle(img, (mid, 34), 17, colour, -1, cv2.LINE_AA)
            text = label
            ty = 78
        else:
            if kind == "size":
                text = "Size " + SIZE_NAMES[st.size_idx]
            elif kind == "glow":
                text = "Glow ON" if st.glow else "Glow OFF"
            else:
                text = label
            ty = 52
        put_text(img, text, (mid - text_width(text, 0.55) // 2, ty), 0.55)

        if active:
            cv2.rectangle(img, (x1 + 3, 3), (x2 - 3, TOOLBAR_H - 3), (255, 255, 0), 2)
        if hover_idx == i:
            cv2.rectangle(img, (x1 + 3, 3), (x2 - 3, TOOLBAR_H - 3), (255, 255, 255), 1)
            bar_end = x1 + 3 + int((bw - 6) * hover_progress)
            cv2.rectangle(img, (x1 + 3, TOOLBAR_H - 9), (bar_end, TOOLBAR_H - 3),
                          (255, 255, 255), -1)
        if i > 0:
            cv2.line(img, (x1, 8), (x1, TOOLBAR_H - 8), (80, 80, 80), 1)


def add_particles(particles, x, y, colour):
    for _ in range(2):
        particles.append([x, y, random.uniform(-2, 2), random.uniform(-3, 1), 18, colour])
    if len(particles) > MAX_PARTICLES:
        del particles[:len(particles) - MAX_PARTICLES]


def draw_particles(img, particles):
    alive = []
    for p in particles:
        p[0] += p[2]
        p[1] += p[3]
        p[3] += 0.15       # gravity
        p[4] -= 1          # life
        if p[4] > 0:
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, p[4] // 6), p[5], -1, cv2.LINE_AA)
            alive.append(p)
    particles[:] = alive


def draw_hud(img, st, gesture, fps):
    h, w = img.shape[:2]

    # mode + fps, top right
    mode = "SLIDE" if st.slide_mode else "DRAW"
    label = "%s MODE   %.0f FPS" % (mode, fps)
    colour = (255, 80, 255) if st.slide_mode else (255, 255, 0)
    y = 12 if st.slide_mode else TOOLBAR_H + 12
    tw = text_width(label, 0.6, 2)
    dark_box(img, w - tw - 30, y, w - 8, y + 34)
    put_text(img, label, (w - tw - 20, y + 24), 0.6, colour, 2)

    # current gesture, bottom left
    labels = SLIDE_LABELS if st.slide_mode else DRAW_LABELS
    desc = labels.get(gesture, gesture.upper())
    tw = text_width(desc, 0.7, 2)
    dark_box(img, 10, h - 52, tw + 36, h - 10)
    put_text(img, desc, (22, h - 24), 0.7, (255, 255, 255), 2)


def draw_help(img, st):
    h, w = img.shape[:2]
    lines = SLIDE_HELP if st.slide_mode else DRAW_HELP
    box_w = max(text_width(s, 0.5) for s in lines) + 30
    box_h = 26 * len(lines) + 16
    x1 = w - box_w - 10
    y1 = h - box_h - 10
    dark_box(img, x1, y1, w - 10, h - 10, 0.6)
    for i, s in enumerate(lines):
        put_text(img, s, (x1 + 14, y1 + 30 + i * 26), 0.5)


def draw_messages(img, st, msgs):
    h, w = img.shape[:2]
    now = time.time()
    if now < msgs.until:
        tw = text_width(msgs.text, 0.75, 2)
        ty = 80 if st.slide_mode else TOOLBAR_H + 80
        dark_box(img, w // 2 - tw // 2 - 16, ty - 30, w // 2 + tw // 2 + 16, ty + 14, 0.65)
        put_text(img, msgs.text, (w // 2 - tw // 2, ty), 0.75, msgs.colour, 2)
    if now < msgs.big_until:
        tw = text_width(msgs.big_text, 2.2, 5)
        put_text(img, msgs.big_text, (w // 2 - tw // 2, h // 2), 2.2, (0, 255, 255), 5)


# ---------------- toolbar actions ----------------
def press_button(i, st, board, msgs):
    kind = BUTTONS[i][1]
    if kind == "color":
        st.colour_idx = i
        st.eraser_on = False
    elif kind == "eraser":
        st.eraser_on = True
    elif kind == "size":
        st.size_idx = (st.size_idx + 1) % len(BRUSH_SIZES)
        msgs.show("Brush size: " + SIZE_NAMES[st.size_idx])
    elif kind == "glow":
        st.glow = not st.glow
        msgs.show("Neon glow ON" if st.glow else "Neon glow OFF")
    elif kind == "undo":
        msgs.show("Undone" if board.undo() else "Nothing to undo")
    elif kind == "clear":
        board.clear()
        msgs.show("Canvas cleared (Undo brings it back)")
    elif kind == "save":
        msgs.show("Saved: " + os.path.basename(board.save(st.glow)))


# ---------------- main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--slides", action="store_true", help="start in slide mode")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    if not download_model():
        return

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print("Could not open the webcam. Try --camera 1, or close other apps using it.")
        return

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, args.width, args.height)

    st = Settings(args.slides)
    msgs = Messages()
    board = None
    voter = GestureVoter()
    hold = HoldTimer()

    smooth_pt = None
    tracked_id = None
    prev_pt = None
    stroking = False
    swipe_points = deque()
    last_swipe = 0.0
    hover_idx = None
    hover_start = 0.0
    hover_done = False
    particles = []
    fps = 0.0
    last_time = time.time()
    start_time = time.time()
    last_ts = -1

    if pyautogui is None:
        msgs.show("pyautogui missing: slide control disabled", 3.0, (0, 0, 255))

    print("Running. Press Q in the camera window to quit (or Ctrl+C here).")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No frame from the camera. Exiting.")
                break

            frame = cv2.flip(frame, 1)   # mirror view
            h, w = frame.shape[:2]
            if board is None or board.img.shape[:2] != (h, w):
                board = Board(w, h)

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else fps * 0.9 + (1.0 / dt) * 0.1

            # mediapipe needs strictly increasing timestamps
            ts = int((now - start_time) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            # 1. find the hand
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, ts)

            lm = None
            raw_gesture = "none"
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                up, thumb_up = get_fingers(lm, w, h)
                raw_gesture = get_gesture(up, thumb_up)
            gesture = voter.update(raw_gesture)

            cx = cy = None
            if lm is not None:
                tid = CURSOR_POINT.get(gesture, 9)
                if tid != tracked_id:
                    smooth_pt = None
                    tracked_id = tid
                smooth_pt = smooth(smooth_pt, np.array([lm[tid].x * w, lm[tid].y * h]))
                cx, cy = int(smooth_pt[0]), int(smooth_pt[1])
            else:
                smooth_pt = None
                tracked_id = None

            # 2. hold gestures
            holds = SLIDE_HOLDS if st.slide_mode else DRAW_HOLDS
            hold_text = SLIDE_HOLD_TEXT if st.slide_mode else DRAW_HOLD_TEXT
            hold_progress, fired = hold.update(gesture, now, holds)
            if fired:
                if st.slide_mode:
                    if gesture == "thumbs_up":
                        send_key("f5", msgs, "Slideshow started")
                    elif gesture == "peace":
                        send_key("b", msgs, "Black screen toggled")
                    elif gesture == "rock":
                        send_key("esc", msgs, "Slideshow ended")
                else:
                    if gesture == "palm":
                        board.clear()
                        msgs.show("Canvas cleared (ROCK or U to undo)")
                    elif gesture == "thumbs_up":
                        msgs.show("Saved: " + os.path.basename(board.save(st.glow)))
                    elif gesture == "rock":
                        msgs.show("Undone" if board.undo() else "Nothing to undo")

            # 3. slide mode / draw mode logic
            hover_progress = 0.0
            pen_down = False
            erasing = False

            if st.slide_mode:
                prev_pt = None
                stroking = False
                hover_idx = None

                # forget points that are too old
                while swipe_points and now - swipe_points[0][0] > SWIPE_TIME:
                    swipe_points.popleft()

                if lm is not None and gesture == "palm":
                    swipe_points.append((now, lm[9].x * w, lm[9].y * h))
                    if len(swipe_points) >= 2:
                        dx = swipe_points[-1][1] - swipe_points[0][1]
                        dy = swipe_points[-1][2] - swipe_points[0][2]
                        far_enough = abs(dx) > SWIPE_DIST * w
                        mostly_horizontal = abs(dy) < 0.7 * abs(dx)
                        if far_enough and mostly_horizontal and now - last_swipe > SWIPE_COOLDOWN:
                            if dx > 0:
                                send_key(KEY_PREV, msgs, None)
                                msgs.big("<< PREV")
                            else:
                                send_key(KEY_NEXT, msgs, None)
                                msgs.big("NEXT >>")
                            last_swipe = now
                            swipe_points.clear()
            else:
                swipe_points.clear()

                # hovering over the toolbar with the peace sign
                if lm is not None and gesture == "peace" and cy < TOOLBAR_H:
                    idx = button_index(cx, w)
                    if idx != hover_idx:
                        hover_idx = idx
                        hover_start = now
                        hover_done = False
                    if idx is not None:
                        need = dwell_time(BUTTONS[idx][1])
                        if hover_done:
                            hover_progress = 1.0
                        else:
                            hover_progress = min((now - hover_start) / need, 1.0)
                        if hover_progress >= 1.0 and not hover_done:
                            hover_done = True
                            press_button(idx, st, board, msgs)
                else:
                    hover_idx = None
                    hover_done = False

                # drawing and erasing
                if lm is not None and gesture in ("point", "three") and cy > TOOLBAR_H:
                    erasing = gesture == "three" or st.eraser_on
                    if not stroking:
                        board.snapshot()
                        stroking = True
                        prev_pt = None
                    pt = (cx, cy)
                    if prev_pt is None or math.hypot(cx - prev_pt[0], cy - prev_pt[1]) > MAX_JUMP:
                        prev_pt = pt
                    if erasing:
                        cv2.line(board.img, prev_pt, pt, (0, 0, 0), ERASER_SIZE)
                        cv2.circle(board.img, pt, ERASER_SIZE // 2, (0, 0, 0), -1)
                    else:
                        colour = st.pen_colour(now)
                        thick = BRUSH_SIZES[st.size_idx]
                        cv2.line(board.img, prev_pt, pt, colour, thick, cv2.LINE_AA)
                        cv2.circle(board.img, pt, thick // 2, colour, -1, cv2.LINE_AA)
                    prev_pt = pt
                    pen_down = True
                else:
                    stroking = False
                    prev_pt = None

            # 4. build the picture to show
            if st.slide_mode:
                disp = frame
            else:
                disp = render(frame, board.img, st.glow, st.dim)
                if pen_down and not erasing:
                    add_particles(particles, cx, cy, st.pen_colour(now))
            draw_particles(disp, particles)
            if not st.slide_mode:
                draw_toolbar(disp, st, hover_idx, hover_progress)

            if lm is not None:
                draw_hand(disp, lm, w, h)
                centre = (cx, cy)
                if not st.slide_mode:
                    if gesture == "point":
                        if st.eraser_on:
                            cv2.circle(disp, centre, ERASER_SIZE // 2, (255, 255, 255), 2, cv2.LINE_AA)
                        else:
                            r = BRUSH_SIZES[st.size_idx] // 2 + 6
                            cv2.circle(disp, centre, r, st.pen_colour(now), 2, cv2.LINE_AA)
                    elif gesture == "three":
                        cv2.circle(disp, centre, ERASER_SIZE // 2, (255, 255, 255), 2, cv2.LINE_AA)
                    elif gesture == "peace":
                        cv2.circle(disp, centre, 16, (255, 255, 255), 2, cv2.LINE_AA)
                if gesture in holds and hold_progress > 0:
                    ring_colour = (0, 255, 0) if hold_progress >= 1.0 else (0, 255, 255)
                    progress_ring(disp, centre, 44, hold_progress, ring_colour)
                    text = hold_text[gesture]
                    put_text(disp, text, (cx - text_width(text, 0.6, 2) // 2, cy - 58),
                             0.6, ring_colour, 2)

            draw_hud(disp, st, gesture, fps)
            draw_messages(disp, st, msgs)
            if st.show_help:
                draw_help(disp, st)

            cv2.imshow(WINDOW, disp)

            # 5. keyboard
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                st.slide_mode = not st.slide_mode
                hold.reset()
                swipe_points.clear()
                prev_pt = None
                stroking = False
                hover_idx = None
                msgs.show("SLIDE MODE" if st.slide_mode else "DRAW MODE")
            elif key == ord("c") and not st.slide_mode:
                board.clear()
                msgs.show("Canvas cleared (U to undo)")
            elif key == ord("u") and not st.slide_mode:
                msgs.show("Undone" if board.undo() else "Nothing to undo")
            elif key == ord("s") and not st.slide_mode:
                msgs.show("Saved: " + os.path.basename(board.save(st.glow)))
            elif key == ord("g"):
                st.glow = not st.glow
                msgs.show("Neon glow ON" if st.glow else "Neon glow OFF")
            elif key == ord("b"):
                st.dim = not st.dim
                msgs.show("Background dim ON" if st.dim else "Background dim OFF")
            elif key == ord("h"):
                st.show_help = not st.show_help
            elif key == ord("f"):
                st.fullscreen = not st.fullscreen
                mode = cv2.WINDOW_FULLSCREEN if st.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, mode)
            elif key in (ord("+"), ord("=")):
                st.size_idx = min(st.size_idx + 1, len(BRUSH_SIZES) - 1)
                msgs.show("Brush size: " + SIZE_NAMES[st.size_idx])
            elif key == ord("-"):
                st.size_idx = max(st.size_idx - 1, 0)
                msgs.show("Brush size: " + SIZE_NAMES[st.size_idx])

    except KeyboardInterrupt:
        pass
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
