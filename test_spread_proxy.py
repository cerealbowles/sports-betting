import unittest

import spread_proxy as sp


class TestPuckLine(unittest.TestCase):
    def test_big_dog_plus_one_and_a_half(self):
        # CHI +360 / -470 (no-vig dog ~0.208). Resolved 0.20-0.25 dogs covered
        # +1.5 about 25-29% of the time; the old normal curve said ~0.50.
        dog = 1 - sp.cover_prob('NHL', 0.792, -1.5)
        self.assertGreater(dog, 0.25)
        self.assertLess(dog, 0.40)

    def test_pick_em_plus_one_and_a_half(self):
        # Coin-flip game: +1.5 is priced about -230 (~0.70), from either side.
        self.assertAlmostEqual(sp.cover_prob('NHL', 0.5, 1.5), 0.74, delta=0.04)
        self.assertAlmostEqual(sp.cover_prob('NHL', 0.5, -1.5), 0.26, delta=0.04)

    def test_model_disagrees_on_favorite(self):
        # Model has home at 0.52 but the market made home the +1.5 dog.
        self.assertGreater(sp.cover_prob('NHL', 0.52, 1.5), 0.7)
        self.assertLess(sp.cover_prob('NHL', 0.52, 1.5), 0.8)

    def test_dog_plus_one_and_a_half_favored(self):
        home = sp.cover_prob('NHL', 0.62, -1.5)
        self.assertAlmostEqual(sp.one_and_half_cover('NHL', 0.62, -1.5), home)
        self.assertGreater(1 - home, 0.5)  # dog +1.5 still covers more often than not

    def test_not_shrunk_toward_half(self):
        # NHL is unvalidated, but the ±1.5 conversion must skip
        # UNVALIDATED_SHRINK or every game would lean to the -1.5 side.
        self.assertNotIn('NHL', sp.VALIDATED_SPORTS)
        self.assertGreater(sp.cover_prob('NHL', 0.45, 1.5), 0.6)

    def test_mlb_run_line(self):
        # Coin flip: DraftKings +1.5 runs about -170 (~0.63).
        self.assertAlmostEqual(sp.cover_prob('MLB', 0.5, 1.5), 0.63, delta=0.03)
        # 60% favorite at -1.5: real price about +140 (~0.42).
        self.assertAlmostEqual(sp.cover_prob('MLB', 0.6, -1.5), 0.42, delta=0.03)
        self.assertEqual(sp.VALIDATED_SPORTS, set())

    def test_non_puck_lines_fall_back(self):
        self.assertIsNone(sp.one_and_half_cover('NHL', 0.6, -2.5))
        self.assertIsNotNone(sp.cover_prob('NHL', 0.6, -2.5))


if __name__ == '__main__':
    unittest.main()
