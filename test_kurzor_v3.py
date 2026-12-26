import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
import kurzor_v3 as k


class Corners(unittest.TestCase):
    pts = [[90,70],[530,92],[64,410],[550,390]]
    size = 640,480

    def test_map(self):
        m = k.transform(self.pts,self.size)
        for tip, expected in zip(self.pts,[(1,1),(1918,1),(1,1078),(1918,1078)]):
            self.assertEqual(k.project(m,tip,(1920,1080),None),expected)

    def test_bad_order(self):
        for pts in (self.pts[::-1],self.pts[:1]*4,[[1,1]]):
            with self.assertRaises(ValueError):
                k.transform(pts,self.size)

    def test_unstable(self):
        self.assertIsNone(k.capture([[20,22]]*4+[[60,22]],self.size))
        self.assertEqual(k.capture([[20,22]]*4+[[21,22]],self.size),[20,22])

    def test_mock_session(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(k.Path,"home",return_value=k.Path(tmp)),
            patch.object(k,"Detector") as detector,
            patch.object(k,"cv2") as ui,
            patch.object(k.ctypes,"windll") as api,
        ):
            import cv2
            (k.Path(tmp)/".johny-gesta").mkdir()
            ui.VideoCapture.return_value.read.return_value=(True,k.np.zeros((480,640,3),k.np.uint8))
            ui.getWindowProperty.return_value=1
            ui.flip.side_effect=cv2.flip
            ui.isContourConvex.side_effect=cv2.isContourConvex
            ui.getPerspectiveTransform.side_effect=cv2.getPerspectiveTransform
            ui.waitKey.side_effect=([-1]*4+[99])*4+[-1,-1,27]
            win=api.user32
            win.GetAsyncKeyState.side_effect=[0,0]*20+[0,32768,0,0,0,0]
            win.GetSystemMetrics.side_effect=[1920,1080]
            detector.return_value.read.side_effect=[("move",p) for p in self.pts for _ in range(5)]+[("move",[320,240])]*3
            k.run()
            self.assertEqual(win.SetCursorPos.call_count,1)
            win.mouse_event.assert_not_called()
            path=k.Path(tmp)/".johny-gesta"/"rohy-v3-0.json"
            self.assertIsNotNone(k.load_profile(path,self.size))
            self.assertIsNone(k.load_profile(path,(800,600)))


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.win = Mock()
        self.m = k.Motion(self.win)
        self.m.feed((500,500),0)

    def test_transition_18fps(self):
        gate = k.Gate()
        def position(ptr):
            ptr._obj.x,ptr._obj.y = 500,500
            return True
        self.win.GetCursorPos.side_effect = position
        seq = [("Pointing_Up",.9,"Index")]*6 + [("None",.8,"")]*2
        seq += [("Victory",.72,"V")]*5 + [("Victory",.53,"V")] + [("Victory",.74,"V")]*19
        for i,(label,score,geo) in enumerate(seq):
            action = gate.step(label,score,round(i*1000/18),geo)
            if action == "move":
                self.m.feed((500,500),i/18)
            else:
                prev = self.m.freeze(gate.armed)
                if action == "click":
                    self.assertEqual(k.send_click(self.win,prev),"KLIK ODOSLANY")
        self.assertEqual([c.args[0] for c in self.win.mouse_event.call_args_list],[2,4])

    def test_cancel_on_mouse_move(self):
        self.win.GetCursorPos.return_value = True
        k.send_click(self.win,(500,500))
        k.send_click(self.win,None)
        self.win.mouse_event.assert_not_called()

    def test_long_transition(self):
        gate = k.Gate()
        for i,label in enumerate(["Pointing_Up"]*5+["None"]*6+["Victory"]*20):
            self.assertNotEqual(gate.step(label,.92,i*56),"click")

    def test_jitter(self):
        for i in range(1,51):
            self.m.feed((500+(-1)**i*6,502),i*.04)
        self.win.SetCursorPos.assert_called_once_with(500,500)

    def test_intermediate_positions(self):
        self.m.feed((800,500),.04)
        for i in range(1,5):
            self.m.advance(.04+i*.008)
        xs = [call.args[0] for call in self.win.SetCursorPos.call_args_list]
        self.assertEqual(len(xs),5)
        self.assertEqual(xs,sorted(set(xs)))
        self.assertLessEqual(xs[-1],800)

    def test_freeze_for_click(self):
        self.m.feed((800,500),.04)
        self.m.advance(.05)
        target = self.m.freeze(True)
        self.m.advance(.08)
        self.assertEqual(self.m.freeze(),target)
        self.assertIsNone(self.m.freeze())
        self.assertEqual(self.win.SetCursorPos.call_count,2)

    def test_stalled_camera(self):
        self.m.feed((800,500),.04)
        self.m.advance(.05)
        self.m.advance(.2)
        self.assertIsNone(self.m.last)
        self.assertEqual(self.win.SetCursorPos.call_count,2)
