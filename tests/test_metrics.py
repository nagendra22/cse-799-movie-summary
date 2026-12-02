"""Run from the repo root:  PYTHONPATH=src python3 -m unittest discover tests"""

import unittest

from tp.metrics import evaluate, window


class WindowTest(unittest.TestCase):
    def test_middle(self):
        self.assertEqual(window(10, 100), [9, 10, 11])

    def test_edges_shift_inward(self):
        self.assertEqual(window(0, 100), [0, 1, 2])
        self.assertEqual(window(99, 100), [97, 98, 99])

    def test_tiny_movie(self):
        self.assertEqual(window(1, 2), [0, 1])


class EvaluateTest(unittest.TestCase):
    gold = {"m": [[5], [10, 11], [20], [30, 31, 32, 33], [40]]}
    n = {"m": 50}

    def test_perfect(self):
        r = evaluate({"m": self.gold["m"]}, self.gold, self.n)
        self.assertEqual((r["TA"], r["PA"], r["D"]), (100, 100, 0))

    def test_hand_computed(self):
        preds = {"m": [[4, 5, 6], [11, 12, 13], [25, 26, 27], [29, 30, 31], [10, 11, 12]]}
        r = evaluate(preds, self.gold, self.n)
        # Gold scenes hit: 5; 11; none; 30, 31; none = 4 of 9.
        self.assertAlmostEqual(r["TA"], 100 * 4 / 9)
        # Turning points with a hit: 3 of 5.
        self.assertAlmostEqual(r["PA"], 60)
        # Closest gaps: 0, 0, 5, 0, 28 scenes, each divided by 50.
        self.assertAlmostEqual(r["D"], 100 * (5 + 28) / 50 / 5)

    def test_wrong_number_of_turning_points(self):
        with self.assertRaises(ValueError):
            evaluate({"m": [[1]]}, self.gold, self.n)


if __name__ == "__main__":
    unittest.main()
