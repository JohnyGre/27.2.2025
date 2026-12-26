"""Windows AirCursor with four-point calibration. Starts with mouse disabled."""
import ctypes
from ctypes.wintypes import POINT
from collections import deque
import json
from math import dist, exp
from threading import Event, Lock, Thread
from time import monotonic
from pathlib import Path
import cv2
import numpy as np
from gesta import Detector, Gate

TITLE = "Gesta V3.2 | F8 pohyb | Esc koniec"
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


def project(matrix, tip, screen, prev=None):
    x, y, z = matrix @ (*tip, 1)
    if z <= 1e-6 or not (-.15 <= x/z <= 1.15 and -.15 <= y/z <= 1.15):
        return None
    point = np.clip([x/z,y/z],0,1) * (np.array(screen)-3) + 1
    return tuple(map(round, point.tolist()))


class Motion:
    """Keep subpixel state and stop output on stale frames or gesture loss."""
    def __init__(self, win):
        self.win = win
        self.lock = Lock()
        self.done = Event()
        self.worker = Thread(target=self.loop, daemon=True)
        self.target = self.pos = self.last = None
        self.failed = False
        self.stamp = self.tick = 0.
        self.mode = 2

    def feed(self, point, now):
        with self.lock:
            if self.target is None or now-self.stamp > .14:
                self.pos = point
                self.tick = now
                self.last = None
            else:
                self.advance(now)
            self.stamp = self.tick = now
            if self.target is None or self.last is None or dist(point,self.target) > (0,4,8,13)[self.mode]:
                self.target = point
            self.advance(now)

    def freeze(self, keep=False):
        with self.lock:
            self.target = None
            last = self.last
            if not keep:
                self.last = None
            return last

    def advance(self, now):
        if self.target is None or self.failed:
            return
        if now-self.stamp > .14:
            self.target = self.last = None
            return
        dt = max(0., min(.035, now-self.tick))
        self.tick = now
        gap = dist(self.target, self.pos)
        tau = .028 + (0,.036,.075,.123)[self.mode] / (1 + (gap/65)**2)
        gain = 1-exp(-dt/tau)
        self.pos = tuple(x + gain*(y-x) for x,y in zip(self.pos,self.target))
        xy = tuple(map(round,self.pos))
        if xy != self.last:
            if self.win.SetCursorPos(*xy):
                self.last = xy
            else:
                self.failed = True
                self.last = self.target = None

    def loop(self):
        while not self.done.wait(.008):
            with self.lock:
                self.advance(monotonic())

    def close(self):
        self.done.set()
        self.worker.join()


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


def send_click(win, prev):
    if prev is None:
        return "Bez ciela - najprv ukazovak"
    current = POINT()
    if not win.GetCursorPos(ctypes.byref(current)) or (current.x,current.y) != prev:
        return "Mys sa pohla - klik zruseny"
    win.mouse_event(2,0,0,0,0)
    win.mouse_event(4,0,0,0,0)
    return "KLIK ODOSLANY"


def run(camera=0):
    win = ctypes.windll.user32
    win.SetProcessDPIAware()
    screen = (win.GetSystemMetrics(0), win.GetSystemMetrics(1))
    path = Path.home()/".johny-gesta"/f"rohy-v3-{camera}.json"
    detector = Detector()
    detector.version = "V3.2"
    cap = cv2.VideoCapture(camera)
    motion = Motion(win)
    motion.worker.start()
    try:
        active = clicks = f8 = False
        size = matrix = None
        stamp, fps = monotonic(), 0.
        samples, corners = deque(maxlen=5), []
        note = ""
        feedback_until = 0
        feedback = ""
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
                motion.freeze()
                samples.clear()
                corners.clear()
                detector.gate = Gate()
            action, tip = detector.read(frame)
            now = monotonic()
            rate = 1/max(.001,now-stamp)
            fps = .9*fps+.1*rate if fps else rate
            stamp = now
            if motion.failed:
                raise RuntimeError("Windows zablokoval pohyb kurzora.")
            down = bool(win.GetAsyncKeyState(0x77) & 0x8000)
            if down and not f8 and matrix is not None:
                active = not active
                clicks = False
                motion.freeze()
                action = None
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
                    "KLIK ZAPNUTY | K vypni" if clicks else "KLIK VYPNUTY | K zapni")
                if action == "move" and tip:
                    point = project(matrix, tip, screen)
                    if point is not None:
                        cv2.circle(frame, (int(point[0]*size[0]/screen[0]),
                                           int(point[1]*size[1]/screen[1])), 8, (255,100,0), 2)
                    if active and point is not None:
                        motion.feed(point,monotonic())
                    else:
                        motion.freeze()
                else:
                    prev = motion.freeze(keep=detector.gate.armed)
                    if action == "click" and active and clicks:
                        feedback = send_click(win, prev)
                        feedback_until = now + 1.2
                if active and clicks:
                    if now < feedback_until:
                        note = feedback
                    elif detector.gate.armed:
                        note = f"Drz V: {detector.gate.progress} %"
                    else:
                        note = "Najprv ukazovak"
                elif active:
                    note = "Stlac K v tomto okne"
                else:
                    note = "Modry kruh ukazuje ciel"
            info = f"V3.2 | {fps:.0f} FPS | filter {motion.mode} (1-3)"
            for idx, line in enumerate((status, info, "R nove rohy | F8 pauza | Esc koniec", note)):
                y = 116 + 25*idx
                cv2.putText(frame, line, (12,y), 0,.58,(0,0,0),4)
                cv2.putText(frame, line, (12,y), 0,.58,(100,255,170),1)
            cv2.imshow(TITLE, frame)
            key = cv2.waitKey(1) & 255
            if key in (27,ord("q")) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (49,50,51):
                motion.mode = key-48
            elif key in (ord("r"),ord("R")):
                motion.freeze()
                matrix = None
                active = clicks = False
                corners.clear()
                samples.clear()
                detector.gate = Gate()
                note = ""
            elif key in (ord("k"),ord("K")) and active:
                clicks = not clicks
                detector.gate = Gate()
                motion.freeze()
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
        motion.close()
        cap.release()
        detector.model.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
