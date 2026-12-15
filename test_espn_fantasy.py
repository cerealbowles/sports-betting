import unittest
from unittest import mock

import espn_fantasy as ef

SEASON, WEEK = 2026, 15
NOW_MS = 1_800_000_000_000
LATER = NOW_MS + 3_600_000
EARLIER = NOW_MS - 3_600_000

# 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX, 1 D/ST, 1 K
SLOTS = {'0': 1, '2': 2, '4': 2, '6': 1, '23': 1, '16': 1, '17': 1, '20': 7, '21': 1}
ELIG = {1: [0, 7, 20, 21], 2: [2, 3, 23, 7, 20, 21], 3: [4, 3, 5, 23, 7, 20, 21],
        4: [6, 5, 23, 7, 20, 21], 5: [17, 20, 21], 16: [16, 20, 21]}

SCHEDULE = {t: {'abbrev': f'T{t}', 'bye': None,
                'games': {WEEK: {'kickoff_ms': LATER, 'opp': t + 1 if t % 2 else t - 1,
                                 'home': bool(t % 2), 'game_id': str(900 + t)}}}
            for t in range(1, 21)}
SCHEDULE[20]['games'] = {}   # team 20 is on bye


def entry(pid, pos_id, proj, slot, team=1, injury='ACTIVE', kickoff=None):
    if kickoff is not None:
        SCHEDULE.setdefault(team, {'abbrev': f'T{team}', 'games': {}})
        SCHEDULE[team]['games'][WEEK] = {'kickoff_ms': kickoff, 'opp': 2, 'home': True, 'game_id': '1'}
    return {'lineupSlotId': slot, 'injuryStatus': injury, 'playerPoolEntry': {
        'lineupLocked': False, 'player': {
            'id': pid, 'fullName': f'P{pid}', 'defaultPositionId': pos_id, 'proTeamId': team,
            'eligibleSlots': ELIG[pos_id],
            'stats': [{'seasonId': SEASON, 'scoringPeriodId': WEEK, 'statSourceId': 1,
                       'statSplitTypeId': 1, 'appliedTotal': proj}]}}}


def roster():
    return [
        entry(1, 1, 20.0, 0, team=3),
        entry(2, 2, 15.0, 2, team=4), entry(3, 2, 6.0, 2, team=5),
        entry(4, 3, 14.0, 4, team=6), entry(5, 3, 12.0, 4, team=7),
        entry(6, 4, 9.0, 6, team=8),
        entry(7, 3, 11.0, 23, team=20),                 # on bye, in FLEX
        entry(8, 16, 7.0, 16, team=9), entry(9, 5, 8.0, 17, team=10),
        entry(10, 2, 13.0, 20, team=11),                # better RB on the bench
        entry(11, 3, 10.5, 20, team=12),
        entry(12, 3, 16.0, 20, team=13, injury='OUT'),  # out, on the bench
    ]


class TestEspnFantasy(unittest.TestCase):
    def setUp(self):
        self.players = ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        self.slots = {int(k): v for k, v in SLOTS.items() if int(k) not in ef.BENCH_SLOTS}

    def test_parse_marks_bye_and_out(self):
        by = {p['id']: p for p in self.players}
        self.assertTrue(by[7]['bye'] and by[7]['out'])
        self.assertEqual(by[7]['eff_proj'], 0.0)
        self.assertTrue(by[12]['out'])
        self.assertEqual(by[12]['injury_label'], 'Out')
        self.assertFalse(by[1]['locked'])

    def test_optimal_lineup_benches_bye_and_promotes_best(self):
        best = ef.optimize(self.players, self.slots)
        self.assertNotIn(7, best)            # bye-week FLEX benched
        self.assertNotIn(12, best)           # OUT player never started
        self.assertNotIn(3, best)            # 6-pt RB2 loses to the 13-pt bench RB
        self.assertIn(10, best)
        self.assertIn(11, best)              # 10.5 WR fills FLEX
        self.assertEqual(len(best), 9)

    def test_swaps_and_gain(self):
        d = ef.build_decisions(self.players, self.slots)
        moved_in = {s['in']['id'] for s in d['swaps'] if s['in']}
        moved_out = {s['out']['id'] for s in d['swaps'] if s['out']}
        self.assertEqual(moved_in, {10, 11})
        self.assertEqual(moved_out, {3, 7})
        self.assertAlmostEqual(d['proj_best'] - d['proj_now'], 13.0 + 10.5 - 6.0 - 0.0, places=1)
        bye_swap = next(s for s in d['swaps'] if s['out'] and s['out']['id'] == 7)
        self.assertEqual(bye_swap['conf'], 1.0)

    def test_locked_player_stays(self):
        locked = roster()
        locked[2] = entry(3, 2, 6.0, 2, team=15, kickoff=EARLIER)   # game already started
        players = ef.parse_roster({'roster': {'entries': locked}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        best = ef.optimize(players, self.slots)
        self.assertEqual(best.get(3), 2)

    def test_beat_prob(self):
        a = {'position': 'WR', 'eff_proj': 15.0, 'out': False}
        b = {'position': 'WR', 'eff_proj': 10.0, 'out': False}
        p = ef.beat_prob(a, b)
        self.assertTrue(0.6 < p < 0.8)
        self.assertAlmostEqual(ef.beat_prob(b, a), 1 - p)
        self.assertEqual(ef.beat_prob(a, dict(b, out=True)), 1.0)
        self.assertEqual(ef.beat_prob(a, dict(a)), 0.5)

    def test_rows_flag_coin_flips(self):
        entries = [entry(1, 3, 12.0, 4, team=3), entry(2, 3, 11.6, 20, team=4)]
        players = ef.parse_roster({'roster': {'entries': entries}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        d = ef.build_decisions(players, {4: 1})
        row = d['rows'][0]
        self.assertEqual(row['player']['id'], 1)
        self.assertEqual(row['alt']['id'], 2)
        self.assertTrue(row['coin_flip'])
        self.assertEqual(d['swaps'], [])

    def test_load_league_finds_my_team_and_opponent(self):
        raw = {'settings': {'name': 'Dynasty', 'rosterSettings': {'lineupSlotCounts': SLOTS},
                            'scheduleSettings': {'matchupPeriods': {'15': [15]}}},
               'teams': [{'id': 1, 'name': 'Mine', 'owners': ['{abc-123}'], 'record': {'overall': {'wins': 9, 'losses': 5}},
                          'roster': {'entries': roster()}},
                         {'id': 2, 'name': 'Them', 'owners': ['{zzz}'],
                          'roster': {'entries': [entry(50, 1, 18.0, 0, team=14)]}}],
               'schedule': [{'matchupPeriodId': 15, 'home': {'teamId': 2}, 'away': {'teamId': 1}}]}
        cfg = {'cookies_for': {}, 'swids': {'{ABC-123}'}, 'leagues': ['1']}
        with mock.patch.object(ef, 'fetch_league', return_value=raw):
            [lg] = ef.load_league('1', SEASON, WEEK, cfg, SCHEDULE, NOW_MS)
        self.assertEqual(lg['key'], '1-1')
        self.assertEqual(lg['team_name'], 'Mine')
        self.assertEqual(lg['record'], '9-5')
        self.assertEqual(lg['opponent']['name'], 'Them')
        self.assertGreater(lg['opponent']['win_best'], lg['opponent']['win_now'])

    def test_load_league_wrong_swid(self):
        raw = {'settings': {}, 'teams': [{'id': 1, 'owners': ['{other}'], 'roster': {'entries': []}}]}
        with mock.patch.object(ef, 'fetch_league', return_value=raw):
            with self.assertRaises(ef.LeagueError):
                ef.load_league('1', SEASON, WEEK, {'cookies_for': {}, 'swids': {'{ME}'}}, SCHEDULE, NOW_MS)

    def test_config_parses_env(self):
        env = {'ESPN_LEAGUE_IDS': ' 111, 222 ,', 'ESPN_S2': 'tok', 'ESPN_SWID': 'abc-def',
               'ESPN_LEAGUE_IDS_2': '222,333', 'ESPN_S2_2': 'tok2', 'ESPN_SWID_2': '{xyz}'}
        with mock.patch.dict('os.environ', env, clear=True):
            c = ef.config()
        self.assertEqual(c['leagues'], ['111', '222', '333'])
        self.assertEqual(c['swids'], {'{ABC-DEF}', '{XYZ}'})
        self.assertEqual(c['logins'], 2)
        self.assertEqual(c['cookies_for']['222'], {'espn_s2': 'tok', 'SWID': '{abc-def}'})   # first login wins
        self.assertEqual(c['cookies_for']['333'], {'espn_s2': 'tok2', 'SWID': '{xyz}'})

    def test_two_logins_same_league_give_two_teams(self):
        raw = {'settings': {'name': 'Shared', 'rosterSettings': {'lineupSlotCounts': SLOTS}},
               'teams': [{'id': 1, 'name': 'A', 'owners': ['{ONE}'], 'roster': {'entries': roster()}},
                         {'id': 4, 'name': 'B', 'owners': ['{TWO}'], 'roster': {'entries': roster()}},
                         {'id': 5, 'name': 'Other', 'owners': ['{THREE}'], 'roster': {'entries': []}}]}
        cfg = {'cookies_for': {}, 'swids': {'{ONE}', '{TWO}'}}
        with mock.patch.object(ef, 'fetch_league', return_value=raw) as f:
            teams = ef.load_league('9', SEASON, WEEK, cfg, SCHEDULE, NOW_MS)
        self.assertEqual(f.call_count, 1)
        self.assertEqual([t['team_name'] for t in teams], ['A', 'B'])
        self.assertEqual({t['key'] for t in teams}, {'9-1', '9-4'})


if __name__ == '__main__':
    unittest.main()
