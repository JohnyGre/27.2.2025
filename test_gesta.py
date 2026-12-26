import unittest
from gesta import Gate, shape


class TestGeometry(unittest.TestCase):
    def test_sideways(self):
        points = [(0, 0, 0)] * 21
        for i in (5, 9, 13, 17):
            points[i:i+4] = [(1,0,0), (2,0,0), (2,1,0), (1,1,0)]
        points[4] = (1,0,0)
        self.assertEqual(shape(points), "Fist")
        points[5:9] = [(x,0,0) for x in range(1,5)]
        self.assertEqual(shape(points), "Index")
        self.assertEqual(shape([(y,-x,z) for x,y,z in points]), "Index")

    def test_fallback(self):
        gate = Gate()
        self.assertEqual([gate.step("None", .91, t, "Index") for t in (0,100,200)],
                         [None, None, "move"])
        self.assertIsNone(gate.step("None", .95, 300, "Fist"))
        self.assertFalse(gate.armed)

    def test_thumb_veto(self):
        gate = Gate()
        for t in range(0, 900, 100):
            self.assertIsNone(gate.step("Thumb_Up", .6, t, "Index"))

    def test_missing_points(self):
        self.assertEqual(shape([]), "")
        self.assertEqual(shape([(0,0,0)]*21), "")


class TestGate(unittest.TestCase):
    def setUp(self):
        self.g = Gate()
        self.assertEqual(self.hold("Pointing_Up", 0, 3), ["move"])

    def hold(self, name, start, count, score=.95):
        return [v for i in range(count) if (v := self.g.step(name, score, start+i*70))]

    def test_once(self):
        self.assertEqual(self.hold("Victory", 210, 25), ["click"])

    def test_brief(self):
        self.assertFalse(self.hold("Victory", 210, 6))

    def test_uncertain(self):
        self.assertFalse(self.hold("Victory", 210, 15, .79))

    def test_lost_or_two(self):
        self.g.step("", 0, 210)
        self.assertFalse(self.hold("Victory", 280, 15))

    def test_pause(self):
        self.g.step("Open_Palm", .99, 210)
        self.assertFalse(self.hold("Victory", 280, 15))

    def test_stalled(self):
        self.assertFalse(self.hold("Victory", 500, 15))


if __name__ == "__main__":
    unittest.main()

