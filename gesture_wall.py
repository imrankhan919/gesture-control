import cv2
import mediapipe as mp
import os, time, urllib.request
import numpy as np

# ─────────────────────────────────────────────
#  AUTO-DOWNLOAD MODEL
# ─────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading hand_landmarker.task model (~8MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("[INFO] Model downloaded!")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MEDIA_FOLDER      = "media"
WINDOW_NAME       = "eSkills Media Wall"
WEBCAM_INDEX      = 1
SCREEN_W          = 1280
SCREEN_H          = 720
MEDIA_W           = int(SCREEN_W * 0.70)
CAM_W             = SCREEN_W - MEDIA_W
GESTURE_COOLDOWN  = 1.2
SWIPE_THRESHOLD   = 0.15
FINGER_HOLD_TIME  = 0.6

# ─────────────────────────────────────────────
#  MEDIAPIPE NEW API SETUP
# ─────────────────────────────────────────────
BaseOptions        = mp.tasks.BaseOptions
HandLandmarker     = mp.tasks.vision.HandLandmarker
HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode  = mp.tasks.vision.RunningMode

options = HandLandmarkerOpts(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.5
)
landmarker = HandLandmarker.create_from_options(options)

# Hand connections — hardcoded (no mp.solutions needed)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # Thumb
    (0,5),(5,6),(6,7),(7,8),        # Index
    (0,9),(9,10),(10,11),(11,12),   # Middle
    (0,13),(13,14),(14,15),(15,16), # Ring
    (0,17),(17,18),(18,19),(19,20), # Pinky
    (5,9),(9,13),(13,17),(5,17),    # Palm
]

# ─────────────────────────────────────────────
#  MEDIA LOADING
# ─────────────────────────────────────────────
SUPPORTED_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VID = {".mp4", ".avi", ".mov", ".mkv"}

def load_media_list(folder):
    items = []
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"[INFO] Created '{folder}' folder. Add your images/videos there.")
        return items
    for f in sorted(os.listdir(folder)):
        ext = os.path.splitext(f)[1].lower()
        if ext in SUPPORTED_IMG:
            items.append({"path": os.path.join(folder, f), "type": "image"})
        elif ext in SUPPORTED_VID:
            items.append({"path": os.path.join(folder, f), "type": "video"})
    print(f"[INFO] Loaded {len(items)} media files.")
    return items

# ─────────────────────────────────────────────
#  FINGER COUNT
# ─────────────────────────────────────────────
def dist(a, b):
    return ((a.x - b.x)**2 + (a.y - b.y)**2) ** 0.5

def is_finger_extended(landmarks, tip, pip, mcp, wrist=0):
    """
    Curl-ratio method: finger extended if tip is farther from wrist than pip,
    AND tip-to-mcp > pip-to-mcp * threshold. Reduces 2 vs 3 confusion.
    """
    tip_to_wrist = dist(landmarks[tip], landmarks[wrist])
    pip_to_wrist = dist(landmarks[pip], landmarks[wrist])
    tip_to_mcp   = dist(landmarks[tip], landmarks[mcp])
    pip_to_mcp   = dist(landmarks[pip], landmarks[mcp])
    return (tip_to_wrist > pip_to_wrist) and (tip_to_mcp > pip_to_mcp * 0.85)

def count_fingers(landmarks):
    count = 0

    # Thumb — horizontal gap check
    if abs(landmarks[4].x - landmarks[3].x) > 0.04:
        count += 1

    # Index  tip=8  pip=6  mcp=5
    if is_finger_extended(landmarks, 8,  6,  5):
        count += 1

    # Middle tip=12 pip=10 mcp=9
    if is_finger_extended(landmarks, 12, 10, 9):
        count += 1

    # Ring   tip=16 pip=14 mcp=13
    if is_finger_extended(landmarks, 16, 14, 13):
        count += 1

    # Pinky  tip=20 pip=18 mcp=17
    if is_finger_extended(landmarks, 20, 18, 17):
        count += 1

    return count

# ─────────────────────────────────────────────
#  DRAW HAND LANDMARKS MANUALLY
# ─────────────────────────────────────────────
def draw_landmarks_manual(frame, landmarks):
    h, w = frame.shape[:2]
    pts  = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for conn in HAND_CONNECTIONS:
        pt1, pt2 = pts[conn[0]], pts[conn[1]]
        cv2.line(frame, pt1, pt2, (0, 200, 100), 2)

    # Draw joints
    for i, pt in enumerate(pts):
        color = (0, 255, 180) if i in [4,8,12,16,20] else (255, 255, 255)
        cv2.circle(frame, pt, 5, color, -1)
        cv2.circle(frame, pt, 5, (0,0,0), 1)

# ─────────────────────────────────────────────
#  SWIPE DETECTOR
# ─────────────────────────────────────────────
class SwipeDetector:
    def __init__(self):
        self.start_x = None

    def update(self, x):
        if self.start_x is None:
            self.start_x = x
            return None
        delta = x - self.start_x
        if abs(delta) > SWIPE_THRESHOLD:
            result = "right" if delta > 0 else "left"
            self.start_x = x
            return result
        return None

    def reset(self):
        self.start_x = None

# ─────────────────────────────────────────────
#  MEDIA RENDERER
# ─────────────────────────────────────────────
class MediaRenderer:
    def __init__(self, media_list):
        self.media_list = media_list
        self.index      = 0
        self.cap        = None
        self.paused     = False
        self._last_frame = None
        self._load_current()

    def _load_current(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        if not self.media_list:
            return
        item = self.media_list[self.index]
        if item["type"] == "video":
            self.cap = cv2.VideoCapture(item["path"])

    def next(self):
        if not self.media_list: return
        self.index = (self.index + 1) % len(self.media_list)
        self._load_current()

    def prev(self):
        if not self.media_list: return
        self.index = (self.index - 1) % len(self.media_list)
        self._load_current()

    def toggle_pause(self):
        self.paused = not self.paused

    def get_frame(self, w, h):
        if not self.media_list:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(blank, "Add media to /media folder",
                        (30, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (160,160,160), 2)
            return blank

        item = self.media_list[self.index]

        if item["type"] == "image":
            img = cv2.imread(item["path"])
            if img is None:
                self.next(); return self.get_frame(w, h)
            self._last_frame = cv2.resize(img, (w, h))
            return self._last_frame

        # Video
        if self.cap and not self.paused:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            if ret:
                self._last_frame = cv2.resize(frame, (w, h))

        if self._last_frame is not None:
            return self._last_frame
        return np.zeros((h, w, 3), dtype=np.uint8)

    def current_name(self):
        if not self.media_list: return "No media"
        return os.path.basename(self.media_list[self.index]["path"])

# ─────────────────────────────────────────────
#  OVERLAY HELPERS
# ─────────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, radius=10, alpha=0.55):
    overlay = img.copy()
    x1,y1 = pt1; x2,y2 = pt2
    cv2.rectangle(overlay, (x1+radius,y1), (x2-radius,y2), color, -1)
    cv2.rectangle(overlay, (x1,y1+radius), (x2,y2-radius), color, -1)
    for cx,cy in [(x1+radius,y1+radius),(x2-radius,y1+radius),
                  (x1+radius,y2-radius),(x2-radius,y2-radius)]:
        cv2.circle(overlay, (cx,cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

def put_text_bg(img, text, pos, scale=0.65, color=(255,255,255), bg=(20,20,20)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = pos
    draw_rounded_rect(img, (x-8, y-th-8), (x+tw+8, y+8), bg, alpha=0.65)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

def draw_cam_ui(panel, gesture_label, finger_count, show_gesture):
    h, w = panel.shape[:2]

    # ── Title bar ──
    draw_rounded_rect(panel, (6, 6), (w-6, 38), (20,20,20), alpha=0.85)
    cv2.putText(panel, "eSkills  |  Gesture Wall",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,180,0), 2)

    # ── Legend box ──
    legends = [
        ("Swipe Left",  "Next ->",    (0, 220, 100)),
        ("Swipe Right", "<- Prev",    (80, 160, 255)),
        ("1 Finger",    "<- Prev",    (80, 160, 255)),
        ("2 Fingers",   "Next ->",    (0, 220, 100)),
        ("5 Fingers",   "Pause/Play", (0, 220, 255)),
    ]
    legend_h    = len(legends) * 26 + 16
    legend_top  = 46
    draw_rounded_rect(panel, (6, legend_top), (w-6, legend_top + legend_h),
                      (15,15,15), alpha=0.80)

    y = legend_top + 22
    for key, val, col in legends:
        # key label
        cv2.putText(panel, key, (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180,180,180), 1)
        # value — right aligned-ish
        (vw, _), _ = cv2.getTextSize(val, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(panel, val, (w - vw - 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1)
        # divider dot
        cv2.circle(panel, (w//2, y - 5), 2, (60,60,60), -1)
        y += 26

    # ── Live finger count ──
    if finger_count >= 0:
        draw_rounded_rect(panel, (6, h-138), (w-6, h-108), (20,20,20), alpha=0.85)
        label = f"Detected:  {finger_count} finger{'s' if finger_count != 1 else ''}"
        cv2.putText(panel, label, (14, h-118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,230,255), 2)

    # ── Gesture badge ──
    if show_gesture and gesture_label:
        badge_colors = {
            "NEXT ->":  (0, 220, 100),
            "<- PREV":  (80, 140, 255),
            "PAUSED":   (0, 220, 255),
            "PLAYING":  (0, 255, 180),
        }
        col = badge_colors.get(gesture_label, (220, 220, 220))
        draw_rounded_rect(panel, (6, h-100), (w-6, h-8), (10,10,10), alpha=0.90)
        # Border line top
        cv2.line(panel, (6, h-100), (w-6, h-100), col, 2)
        (tw, _), _ = cv2.getTextSize(gesture_label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cx = (w - tw) // 2
        cv2.putText(panel, gesture_label, (cx, h-38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    media_list = load_media_list(MEDIA_FOLDER)
    renderer   = MediaRenderer(media_list)
    swipe_det  = SwipeDetector()
    cap        = cv2.VideoCapture(WEBCAM_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, SCREEN_W, SCREEN_H)

    last_gesture_time     = 0
    gesture_label         = ""
    gesture_display_until = 0
    finger_count          = -1
    prev_finger_count     = -1
    finger_hold_start     = 0

    print("[INFO] Running! Press F = fullscreen, Q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        now   = time.time()

        # ── MediaPipe Detection (new Tasks API) ──
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result    = landmarker.detect(mp_image)

        finger_count = -1
        swipe_result = None

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]  # first hand

            draw_landmarks_manual(frame, landmarks)

            wrist_x      = landmarks[0].x
            finger_count = count_fingers(landmarks)
            swipe_result = swipe_det.update(wrist_x)

            # Finger hold logic
            if finger_count == prev_finger_count:
                if now - finger_hold_start >= FINGER_HOLD_TIME:
                    # trigger finger action
                    action = f"finger_{finger_count}"
                    finger_hold_start = now + 9999  # prevent re-trigger until change
                else:
                    action = None
            else:
                prev_finger_count = finger_count
                finger_hold_start = now
                action = None
        else:
            swipe_det.reset()
            prev_finger_count = -1
            action = None

        # ── Trigger actions with cooldown ──
        if now - last_gesture_time > GESTURE_COOLDOWN:
            if swipe_result == "left":
                renderer.next()
                gesture_label = "NEXT ->"
                last_gesture_time = gesture_display_until = now + 1.5
            elif swipe_result == "right":
                renderer.prev()
                gesture_label = "<- PREV"
                last_gesture_time = gesture_display_until = now + 1.5
            elif action == "finger_1":
                renderer.prev()
                gesture_label = "<- PREV"
                last_gesture_time = gesture_display_until = now + 1.5
            elif action == "finger_2":
                renderer.next()
                gesture_label = "NEXT ->"
                last_gesture_time = gesture_display_until = now + 1.5
            elif action == "finger_5":
                renderer.toggle_pause()
                gesture_label = "PAUSED" if renderer.paused else "PLAYING"
                last_gesture_time = gesture_display_until = now + 1.5

        show_badge = now < gesture_display_until

        # ── Build panels ──
        media_panel = renderer.get_frame(MEDIA_W, SCREEN_H)

        # Media info bar
        put_text_bg(media_panel,
                    f"[{renderer.index+1}/{max(len(media_list),1)}]  {renderer.current_name()}",
                    (14, SCREEN_H - 16), scale=0.52)

        if renderer.paused:
            put_text_bg(media_panel, "  PAUSED  ",
                        (MEDIA_W//2 - 70, 50), scale=1.0,
                        color=(0,255,200), bg=(20,20,20))

        cam_panel = cv2.resize(frame, (CAM_W, SCREEN_H))
        cv2.line(cam_panel, (0,0), (0,SCREEN_H), (60,60,60), 2)
        draw_cam_ui(cam_panel, gesture_label, finger_count, show_badge)

        # ── Final composite ──
        canvas = np.hstack([media_panel, cam_panel])
        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            cv2.setWindowProperty(WINDOW_NAME,
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)

    cap.release()
    if renderer.cap:
        renderer.cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()