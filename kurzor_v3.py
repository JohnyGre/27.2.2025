"""Windows AirCursor with four-point calibration. Starts with mouse disabled."""
import ctypes
from ctypes.wintypes import POINT
from collections import deque
import json
from math import dist
from pathlib import Path
import cv2
import numpy as np
from gesta import Detector, Gate

TITLE = "Gesta V3 | F8 pohyb | Esc koniec"
NAMES = ("VLAVO HORE", "VPRAVO HORE", "VLAVO DOLE", "VPRAVO DOLE")
TARGETS = np.float32([[0,0], [1,0], [0,1], [1,1]])


def transform(corners, size):
    p = np.float32(corners)
    if p.shape != (4,2) or not np.isfinite(p).all() or (p < 0).any() or (p >= size).any():
        raise ValueError("Body mimo obrazu")
    tl, tr, bl, br = p
    if (min(tr[0]-tl[0], br[0]-bl[0]) < size[0]*.15
            or min(bl[1]-tl[1], br[1]-tr[1]) < size[1]*.15
            or not cv2.isContourConvex(p[[0,1,3,2]])):
        raise ValueError("Skontroluj poradie a rozostup rohov")
    matrix = cv2.getPerspectiveTransform(p, TARGETS)
    if min((p @ matrix[2,:2] + matrix[2,2])) <= 0 or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Prilis sikma plocha")
    return matrix


def project(matrix, tip, screen, prev):
    x, y, z = matrix @ (*tip, 1)
    if z <= 1e-6 or not (-.15 <= x/z <= 1.15 and -.15 <= y/z <= 1.15):
        return None
    point = np.clip([x/z,y/z],0,1) * (np.array(screen)-3) + 1
    if prev is not None:
        delta = dist(point, prev)
        if delta < 4:
            return prev
        point = prev + (point - prev) * min(.86, .18 + delta/180)
    return tuple(map(round, point.tolist()))


def load_profile(path, size):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("size", list(size)) == list(size):
            return transform(data["corners"], size)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass


def capture(samples, size):
    if len(samples) < 5:
        return None
    point = np.median(samples, axis=0)
    if max(dist(point, s) for s in samples) > .035 * min(size):
        return None
    return point.astype(int).tolist()


def run(camera=0):
    win = ctypes.windll.user32
    win.SetProcessDPIAware()
    screen = (win.GetSystemMetrics(0), win.GetSystemMetrics(1))
    path = Path.home()/".johny-gesta"/f"rohy-v3-{camera}.json"
    detector = Detector()
    cap = cv2.VideoCapture(camera)
    try:
        active = clicks = f8 = False
        prev = size = matrix = None
        samples, corners = deque(maxlen=5), []
        note = ""
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Kamera nedostupna. Zavri ostatne programy s kamerou.")
            if win.GetAsyncKeyState(27) & 0x8000:
                break
            frame = cv2.flip(frame, 1)
            if size != frame.shape[1::-1]:
                size = frame.shape[1::-1]
                matrix = load_profile(path, size)
                if matrix is None and not path.exists():
                    for name in ("calibration_gesta.json", "calibration.json"):
                        matrix = load_profile(Path(__file__).with_name(name), size)
                        if matrix is not None:
                            note = "Stare rohy - over polohu alebo R"
                            break
                active = clicks = False
                prev = None
                samples.clear()
                corners.clear()
                detector.gate = Gate()
            action, tip = detector.read(frame)
            down = bool(win.GetAsyncKeyState(0x77) & 0x8000)
            if down and not f8 and matrix is not None:
                active = not active
                clicks = False
                prev = action = None
                detector.gate = Gate()
            f8 = down
            if action == "move" and tip:
                samples.append(tip)
            else:
                samples.clear()
            if matrix is None:
                ready = capture(samples, size)
                status = f"{len(corners)+1}/4 {NAMES[len(corners)]}  " + (
                    "stlac C" if ready is not None else "drz ukazovak")
                x, y = TARGETS[len(corners)]
                cv2.circle(frame, (int(x*(size[0]-40))+20, int(y*(size[1]-40))+20),
                           13, (0,255,255), 3)
            else:
                status = "PAUZA | F8 zapni pohyb" if not active else (
                    "POHYB + KLIK | K vypni klik" if clicks else "POHYB | K povol klik")
                if action == "move" and tip:
                    point = project(matrix, tip, screen, prev)
                    if point is not None:
                        cv2.circle(frame, (int(point[0]*size[0]/screen[0]),
                                           int(point[1]*size[1]/screen[1])), 8, (255,100,0), 2)
                    if active:
                        prev = point
                        if point is not None and not win.SetCursorPos(*point):
                            active = clicks = False
                            prev = None
                elif action == "click" and active and clicks and prev is not None:
                    current = POINT()
                    if win.GetCursorPos(ctypes.byref(current)) and (current.x,current.y) == prev:
                        win.mouse_event(2,0,0,0,0)
                        win.mouse_event(4,0,0,0,0)
                    prev = None
                elif not detector.gate.armed:
                    prev = None
            for idx, line in enumerate((status, "R nove rohy | F8 pauza | Esc koniec", note)):
                y = 116 + 25*idx
                cv2.putText(frame, line, (12,y), 0,.58,(0,0,0),4)
                cv2.putText(frame, line, (12,y), 0,.58,(100,255,170),1)
            cv2.imshow(TITLE, frame)
            key = cv2.waitKey(1) & 255
            if key in (27,ord("q")) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"),ord("R")):
                matrix = prev = None
                active = clicks = False
                corners.clear()
                samples.clear()
                detector.gate = Gate()
                note = ""
            elif key in (ord("k"),ord("K")) and active:
                clicks = not clicks
                detector.gate = Gate()
                prev = None
            elif matrix is None and key in (ord("c"),ord("C"),ord("a"),ord("A")):
                if ready is None:
                    note = "Pockaj na vyzvu stlac C"
                    continue
                corners.append(ready)
                samples.clear()
                note = ""
                if len(corners) == 4:
                    try:
                        matrix = transform(corners, size)
                    except ValueError as err:
                        note = str(err)
                        corners.clear()
                        continue
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(size=size, corners=corners)), encoding="utf-8")
                    tmp.replace(path)
                    note = "Ulozene - modry kruh ukazuje ciel"
                    detector.gate = Gate()
    finally:
        cap.release()
        detector.model.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
