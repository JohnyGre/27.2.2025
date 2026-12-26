import unittest
from gesta import Gate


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
