"""Local MediaPipe gesture preview and optional AirCursor backend."""
from pathlib import Path
from math import dist
import time
import urllib.request
import zipfile

URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
       "gesture_recognizer/float16/1/gesture_recognizer.task")


def shape(points):
    """3D chord / chain length is independent of hand rotation and scale."""
    if len(points) != 21:
        return ""
    ratios = []
    for i in (5, 9, 13, 17):
        length = sum(dist(points[j], points[j+1]) for j in range(i, i+3))
        if length < 1e-6:
            return ""
        ratios.append(dist(points[i], points[i+3]) / length)
    index, middle, ring, little = ratios
    if (min(index, middle) >= .9 and max(ring, little) < .86
            and dist(points[8], points[12]) > .32 * dist(points[0], points[9])):
        return "V"
    if index >= .92 and middle < .84 and max(ring, little) < .88:
        return "Index"
    if max(ratios) < .81 and dist(points[4], points[9]) < .8 * dist(points[0], points[9]):
        return "Fist"
    return ""


class Gate:
    """One click per hold. Require fresh pointing after loss or a click."""
    def __init__(self):
        self.last = -1000
        self.label = ""
        self.armed = False
        self.count = 0
        self.confirmed = -1000
        self.progress = 0

    def step(self, label, score, ms, geometry=""):
        if ms - self.last > 250 or not label or label == "Open_Palm":
            self.armed = False
            self.label = ""
        self.last = ms
        self.progress = 0
        fallback = geometry == "Index" and label in ("None", "Pointing_Up")
        if fallback:
            label = "Pointing_Up"
        victory = label == "Victory" and (score >= .80 or (geometry == "V" and score >= .65))
        pointing = label == "Pointing_Up" and (fallback or score >= .80)
        if geometry == "Fist" or not (pointing or victory):
            # Freeze the cursor while the second finger unfolds. Only a
            # confirmed V frame can finish a click, never an unknown frame.
            if (self.armed and geometry != "Fist" and ms-self.confirmed <= 200
                    and label in ("None", "Victory", "Pointing_Up")):
                return
            self.label = ""
            self.armed = False
            return
        self.confirmed = ms
        if label != self.label:
            self.label, self.start, self.count = label, ms, 0
        self.count += 1
        if self.count < 3:
            return
        if label == "Pointing_Up" and ms - self.start >= (180 if fallback else 120):
            self.armed = True
            return "move"
        if victory and self.armed:
            self.progress = min(100, int((ms-self.start)*100/450), self.count*20)
            if self.progress == 100:
                self.armed = False
                return "click"


def model_file():
    path = Path.home() / ".johny-gesta" / "gesture-v1.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Stahujem model MediaPipe od Google...")
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        with zipfile.ZipFile(tmp) as archive:
            if archive.testzip() or "hand_gesture_recognizer.task" not in archive.namelist():
                raise ValueError("Chybny model")
        tmp.replace(path)
    return path


class Detector:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        opts = vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_file().read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        self.model = vision.GestureRecognizer.create_from_options(opts)
        self.gate = Gate()
        self.ms = -1
        self.clicks = 0

    def read(self, frame):
        import cv2
        self.ms = max(self.ms + 1, time.monotonic_ns() // 1000000)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.model.recognize_for_video(img, self.ms)
        n = len(result.hand_landmarks)
        label, score, tip = "", 0., None
        if n == 1:
            h, w = frame.shape[:2]
            for i, point in enumerate(result.hand_landmarks[0]):
                xy = int(point.x*w), int(point.y*h)
                cv2.circle(frame, xy, 6 if i == 8 else 3, (20, 230, 190), -1)
                if i == 8:
                    tip = xy
            if result.gestures and result.gestures[0]:
                best = result.gestures[0][0]
                label, score = best.category_name, best.score
        geometry = ""
        if n == 1 and result.hand_world_landmarks and label in ("None", "Pointing_Up", "Closed_Fist", "Victory"):
            geometry = shape([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]])
        action = self.gate.step(label, score, self.ms, geometry)
        self.clicks += int(action == "click")
        status = f"{label} {score:.0%}" if label else ("Dve ruky - pauza" if n else "Bez ruky")
        geo = {"Index": "ukazovak", "Fist": "past", "V": "V"}.get(geometry, "-")
        for y, line in ((58, f"{getattr(self, 'version', 'v2')} AI: {status} | tvar: {geo}"),
                        (84, f"Akcia: {action or '-'} | V: {self.clicks}")):
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 240, 255), 1)
        return action, tip


def preview(camera):
    import cv2
    detector = Detector()
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Kamera nedostupna. Skus ine cislo kamery.")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Chyba citania kamery")
            frame = cv2.flip(frame, 1)
            detector.read(frame)
            cv2.imshow("TEST - bez klikania - ESC", frame)
            if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty(
                    "TEST - bez klikania - ESC", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        detector.model.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys, os
    preview(int(sys.argv[1]) if len(sys.argv) > 1 else int(os.getenv("GESTA_CAMERA") or 0))

