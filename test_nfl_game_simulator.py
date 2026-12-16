import random
import unittest
from unittest import mock

import nfl_game_simulator as gs


def _side(plays):
    return {'drives': [{'points': 0, 'quarter': 1, 'outcome': 'punt'}], 'bonus_points': [], 'plays': plays}


class TestDrawAlignment(unittest.TestCase):
    """Draw index i must be the same simulated game for every player, or
    every pairing reader (correlations, stacks, lineup totals) is wrong."""

    SHARES = {'qb_id': 'qb', 'rush_shares': {'rb': 1.0},
              'rec_shares': {'wr1': 0.95, 'wr5': 0.05}}

    def _run(self, n):
        rng = random.Random(3)

        def fake_game(pools, rng_, **kw):
            plays = [{'play_type': 'Pass Reception', 'yards_gained': 10}] * rng_.randint(0, 3)
            return {'home': _side(plays), 'away': _side([])}

        with mock.patch.object(gs.nfl_stats_db, 'get_team_usage_shares_db', return_value=self.SHARES), \
             mock.patch.object(gs, '_team_grades', return_value=(None, None)), \
             mock.patch.object(gs, 'simulate_game', side_effect=fake_game):
            return gs.simulate_matchup('1', '2', n=n, rng=rng, pools=object())

    def test_every_creditable_player_has_a_draw_per_run(self):
        home = self._run(60)['players']['home']
        for pid in ('qb', 'rb', 'wr1', 'wr5'):
            self.assertEqual(len(home[pid]['sim']), 60, pid)

    def test_zero_touch_runs_score_zero(self):
        home = self._run(60)['players']['home']
        # rb never gets a rush in the fake games, so every run is a zero
        self.assertEqual(set(home['rb']['sim']), {0.0})
        # the rarely-targeted wr5 is mostly zeros, not a touched-only sample
        self.assertGreater(home['wr5']['sim'].count(0.0), 40)

    def test_creditable_players(self):
        self.assertEqual(gs._creditable_players(self.SHARES), {'qb', 'rb', 'wr1', 'wr5'})
        self.assertEqual(gs._creditable_players({}), set())


class TestCorrelationCard(unittest.TestCase):
    def test_skips_short_and_rarely_used_players(self):
        import nfl_sim_detail as sd
        qb = [float(i % 10) for i in range(100)]
        wr = [v * 2 for v in qb]
        rare = [v if i < 10 else 0.0 for i, v in enumerate(wr)]   # scores in 10% of runs
        short = wr[:40]                                            # pre-fix touched-only row
        mk = lambda n, d: {'name': n, 'team': 'X', 'sim_draws': d}
        out = sd._correlations([mk('qb', qb), mk('wr', wr), mk('rare', rare), mk('short', short)], 100)
        self.assertEqual([(c['a'], c['b']) for c in out], [('qb (X)', 'wr (X)')])


if __name__ == '__main__':
    unittest.main()
