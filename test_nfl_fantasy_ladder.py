import unittest

import nfl_fantasy as nf


class LadderTests(unittest.TestCase):
    def test_factor_matches_design_examples(self):
        # Design copy: Kyler Murray's +52% lifts 18.2 to ~22.0; Goff's -64% drops 16.7 to ~12.4.
        self.assertAlmostEqual(18.2 * nf.matchup_factor(52), 21.99, places=1)
        self.assertAlmostEqual(16.7 * nf.matchup_factor(-64), 12.42, places=1)
        self.assertEqual(nf.matchup_factor(None), 1.0)
        self.assertEqual(nf.matchup_factor(-500), 0.0)

    def test_tiers(self):
        self.assertEqual(nf.start_sit_tier('QB', 19), 'MUST START')
        self.assertEqual(nf.start_sit_tier('QB', 18.9), 'SOLID')
        self.assertEqual(nf.start_sit_tier('TE', 7.5), 'SOLID')
        self.assertEqual(nf.start_sit_tier('WR', 6.9), 'BENCH')
        self.assertIsNone(nf.start_sit_tier('DST', 10))

    def test_ladder_moves(self):
        ps = [{'name': 'A', 'position': 'RB', 'point': 15, 'adj_point': 13},
              {'name': 'B', 'position': 'RB', 'point': 12, 'adj_point': 17}]
        ladder = nf.start_sit_ladder(ps, 'RB')
        self.assertEqual([t['name'] for t in ladder], ['MUST START', 'SOLID', 'RISKY', 'BENCH'])
        self.assertEqual(ladder[0]['players'][0]['name'], 'B')
        self.assertEqual(ladder[0]['players'][0]['move'], 1)
        self.assertEqual(ladder[1]['players'][0]['move'], -1)


class RangeTests(unittest.TestCase):
    def test_ranges_from_combined_and_dst_spread(self):
        pool = [{'position': 'RB', 'projection': 12.0, 'combined': 12.0, 'comb_floor': 5.4, 'comb_ceiling': 20.6},
                {'position': 'DST', 'projection': 7.0, 'combined': None, 'stddev': 4.0},
                {'position': 'DST', 'projection': 6.0, 'combined': None, 'stddev': None}]
        nf.attach_ranges(pool)
        self.assertEqual((pool[0]['floor'], pool[0]['point'], pool[0]['ceiling']), (5.4, 12.0, 20.6))
        self.assertEqual((pool[1]['floor'], pool[1]['point'], pool[1]['ceiling']), (1.9, 7.0, 12.1))
        self.assertEqual((pool[2]['floor'], pool[2]['ceiling']), (6.0, 6.0))

    def test_lineup_range(self):
        lineup = [{'point': 20.0, 'floor': 10.0, 'ceiling': 30.0}, {'point': 10.0, 'floor': 5.0, 'ceiling': 15.0, 'mult': 1.5}]
        r = nf.lineup_range(lineup, target=35)
        self.assertEqual(r['median'], 35.0)
        self.assertEqual(r['p_target'], 50)
        sd = ((20 / 2.5632) ** 2 + (15 / 2.5632) ** 2) ** 0.5
        self.assertAlmostEqual(r['ceiling'], round(35 + 1.2816 * sd, 1), places=1)
        self.assertGreater(nf.lineup_range(lineup, target=20)['p_target'], 90)


class CombinedProjectionTests(unittest.TestCase):
    def test_implied_points(self):
        self.assertEqual(nf.implied_team_points(-3.0, 47.0, True), 25.0)
        self.assertEqual(nf.implied_team_points(-3.0, 47.0, False), 22.0)
        self.assertIsNone(nf.implied_team_points(None, 47.0, True))

    def test_qb_uses_market(self):
        c = nf.combined_projection('QB', 20.0, 27.0)
        self.assertTrue(c['uses_market'])
        self.assertAlmostEqual(c['point'], round(-4.771 + 0.528 * 20 + 0.578 * 27, 1))
        self.assertLess(c['floor'], c['point'])
        self.assertGreater(c['ceiling'], c['point'])

    def test_qb_without_line_falls_back(self):
        c = nf.combined_projection('QB', 18.0, None)
        self.assertFalse(c['uses_market'])
        self.assertEqual(c['point'], 18.0)

    def test_rec_is_projection_and_floor_clamped(self):
        c = nf.combined_projection('TE', 2.0, 30.0)
        self.assertEqual(c['point'], 2.0)
        self.assertEqual(c['floor'], 0.0)
        self.assertIsNone(nf.combined_projection('DST', 8.0, 20.0))


if __name__ == '__main__':
    unittest.main()
