import unittest
from unittest.mock import patch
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
            self.assertEqual(win.SetCursorPos.call_count,2)
            win.mouse_event.assert_not_called()
            path=k.Path(tmp)/".johny-gesta"/"rohy-v3-0.json"
            self.assertIsNotNone(k.load_profile(path,self.size))
            self.assertIsNone(k.load_profile(path,(800,600)))
