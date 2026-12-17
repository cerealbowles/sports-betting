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
        with mock.patch.object(ef, 'fetch_league', return_value=raw), mock.patch.object(ef, 'fetch_players', return_value=[]):
            [lg] = ef.load_league('1', SEASON, WEEK, cfg, SCHEDULE, NOW_MS)
        self.assertEqual(lg['key'], '1-1')
        self.assertEqual(lg['team_name'], 'Mine')
        self.assertEqual(lg['record'], '9-5')
        self.assertEqual(lg['opponent']['name'], 'Them')
        self.assertGreater(lg['opponent']['win_best'], lg['opponent']['win_now'])

    def test_load_league_wrong_swid(self):
        raw = {'settings': {}, 'teams': [{'id': 1, 'owners': ['{other}'], 'roster': {'entries': []}}]}
        with mock.patch.object(ef, 'fetch_league', return_value=raw), mock.patch.object(ef, 'fetch_players', return_value=[]):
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
        with mock.patch.object(ef, 'fetch_league', return_value=raw) as f, mock.patch.object(ef, 'fetch_players', return_value=[]):
            teams = ef.load_league('9', SEASON, WEEK, cfg, SCHEDULE, NOW_MS)
        self.assertEqual(f.call_count, 1)
        self.assertEqual([t['team_name'] for t in teams], ['A', 'B'])
        self.assertEqual({t['key'] for t in teams}, {'9-1', '9-4'})

    def test_best_lineup_matches_exact_optimizer(self):
        cands = [(p, p['eff_proj']) for p in self.players]
        total, chosen = ef.best_lineup(cands, self.slots)
        best = ef.optimize(self.players, self.slots)
        by = {p['id']: p for p in self.players}
        self.assertAlmostEqual(total, sum(by[i]['eff_proj'] for i in best), places=1)
        self.assertEqual({p['id'] for p, _ in chosen}, set(best))

    def _with_weeks(self, players, weeks, later=None):
        for p in players:
            p['weekly'] = {w: (p['eff_proj'] if w == weeks[0] else (later or {}).get(p['id'], p['eff_proj'])) for w in weeks}
        return players

    def fa(self, pid, pos_id, pts_by_week, team=14):
        e = {'status': 'FREEAGENT', 'player': {'id': pid, 'fullName': f'FA{pid}', 'defaultPositionId': pos_id,
             'proTeamId': team, 'eligibleSlots': ELIG[pos_id], 'ownership': {'percentOwned': 12.0, 'percentChange': 3.1},
             'stats': [{'seasonId': SEASON, 'scoringPeriodId': w, 'statSourceId': 1, 'statSplitTypeId': 1,
                        'appliedTotal': v} for w, v in pts_by_week.items()]}}
        sched = dict(SCHEDULE)
        sched[team] = {'abbrev': 'T14', 'games': {w: {'kickoff_ms': LATER, 'opp': 1, 'home': True, 'game_id': '9'} for w in pts_by_week}}
        return ef._fa_view(e, SEASON, WEEK, list(pts_by_week), sched, NOW_MS)

    def test_pickup_finds_upgrade_and_right_drop(self):
        weeks = [WEEK, WEEK + 1]
        players = self._with_weeks(self.players, weeks)
        qb = self.fa(90, 1, {WEEK: 26.0, WEEK + 1: 25.0})       # beats the 20-pt QB both weeks
        dud = self.fa(91, 3, {WEEK: 1.0, WEEK + 1: 1.0})        # helps nobody
        picks = ef.score_pickups(players, [qb, dud], self.slots, weeks, weeks)
        self.assertEqual([p['player']['id'] for p in picks], [90])
        self.assertAlmostEqual(picks[0]['gain_matchup'], 11.0, places=1)   # (26-20) + (25-20)
        # Dropped player must not cost points: a bench guy, never the QB being replaced... or the
        # replaced QB itself (also zero-cost). Either way the gain stays the full upgrade.
        self.assertNotIn(picks[0]['drop']['id'], {2, 4, 5, 10, 11})

    def test_pickups_are_a_sequence_with_distinct_drops(self):
        weeks = [WEEK]
        players = self._with_weeks(self.players, weeks)
        fas = [self.fa(300 + i, 3, {WEEK: 30.0 - i}) for i in range(4)]     # four great WRs
        picks = ef.score_pickups(players, fas, self.slots, weeks, weeks)
        drops = [p['drop']['id'] for p in picks]
        self.assertEqual(len(drops), len(set(drops)))
        self.assertTrue(all(p['gain_matchup'] > 0 for p in picks))
        gains = [p['gain_matchup'] for p in picks]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_pickup_skips_fa_whose_game_started(self):
        qb = self.fa(92, 1, {WEEK: 40.0})
        sched_started = dict(SCHEDULE)
        e = {'status': 'FREEAGENT', 'player': {'id': 93, 'fullName': 'Late', 'defaultPositionId': 1, 'proTeamId': 16,
             'eligibleSlots': ELIG[1], 'stats': [{'seasonId': SEASON, 'scoringPeriodId': WEEK, 'statSourceId': 1,
             'statSplitTypeId': 1, 'appliedTotal': 40.0}]}}
        sched_started[16] = {'abbrev': 'T16', 'games': {WEEK: {'kickoff_ms': EARLIER, 'opp': 1, 'home': True, 'game_id': '8'}}}
        late = ef._fa_view(e, SEASON, WEEK, [WEEK], sched_started, NOW_MS)
        self.assertEqual(late['weekly'][WEEK], 0.0)
        self.assertEqual(qb['weekly'][WEEK], 40.0)

    def test_best_available_groups_by_position(self):
        fas = [self.fa(100 + i, 2, {WEEK: float(i)}) for i in range(5)] + [self.fa(200, 16, {WEEK: 9.0})]
        avail = dict(ef.best_available(fas, [WEEK]))
        self.assertEqual([f['proj'] for f in avail['RB']], [4.0, 3.0, 2.0])
        self.assertEqual(avail['D/ST'][0]['id'], 200)

    def test_two_week_matchup_counts_both_weeks(self):
        raw = {'settings': {'name': 'Playoffs', 'rosterSettings': {'lineupSlotCounts': SLOTS},
                            'scheduleSettings': {'matchupPeriods': {'15': [16, 15]}}},
               'status': {'finalScoringPeriod': 16},
               'teams': [{'id': 1, 'name': 'Mine', 'owners': ['{ME}'], 'roster': {'entries': roster()}},
                         {'id': 2, 'name': 'Them', 'owners': ['{X}'], 'roster': {'entries': [entry(50, 1, 18.0, 0, team=14)]}}],
               'schedule': [{'matchupPeriodId': 15, 'home': {'teamId': 1}, 'away': {'teamId': 2}}]}
        future = [{'player': {'id': 50, 'proTeamId': 14, 'stats': [{'seasonId': SEASON, 'scoringPeriodId': w,
                   'statSourceId': 1, 'statSplitTypeId': 1, 'appliedTotal': 18.0} for w in (15, 16)]}}]
        sched = {k: dict(v, games={**v['games'], **({16: dict(v['games'][15])} if 15 in v['games'] else {})}) for k, v in SCHEDULE.items()}
        cfg = {'cookies_for': {}, 'swids': {'{ME}'}}
        with mock.patch.object(ef, 'fetch_league', return_value=raw), \
             mock.patch.object(ef, 'fetch_players', side_effect=lambda *a, **k: [] if k.get('free_agents') else future):
            [lg] = ef.load_league('1', SEASON, WEEK, cfg, sched, NOW_MS)
        self.assertEqual(lg['opponent']['weeks'], [15, 16])
        self.assertAlmostEqual(lg['opponent']['proj'], 36.0, places=1)       # 18 + 18
        self.assertEqual(lg['matchup_weeks'], [15, 16])

    def test_game_states_parse_clock(self):
        board = {'events': [
            {'id': 1, 'competitions': [{'status': {'period': 3, 'displayClock': '7:30', 'type': {'state': 'in', 'shortDetail': '7:30 - 3rd'}}}]},
            {'id': 2, 'competitions': [{'status': {'period': 4, 'displayClock': '0:00', 'type': {'state': 'post', 'shortDetail': 'Final'}}}]},
            {'id': 3, 'competitions': [{'status': {'period': 0, 'displayClock': '0:00', 'type': {'state': 'pre', 'shortDetail': '12/20 - 1:00 PM'}}}]},
        ]}
        with mock.patch.object(ef, '_get', return_value=board):
            st = ef.game_states(SEASON, WEEK)
        self.assertAlmostEqual(st['1']['frac_left'], 22.5 / 60, places=3)   # 37.5 min played
        self.assertEqual(st['2']['frac_left'], 0.0)
        self.assertEqual(st['3']['state'], 'pre')
        self.assertEqual(st['1']['label'], '7:30 - 3rd')

    def test_live_points(self):
        live = {'eff_proj': 20.0, 'actual': 8.0, 'out': False, 'game_id': '1', 'position': 'WR'}
        done = {'eff_proj': 20.0, 'actual': 31.0, 'out': False, 'game_id': '2', 'position': 'WR'}
        later = {'eff_proj': 20.0, 'actual': None, 'out': False, 'game_id': '3', 'position': 'WR'}
        states = {'1': {'state': 'in', 'label': 'Half', 'frac_left': 0.5},
                  '2': {'state': 'post', 'label': 'Final', 'frac_left': 0.0}}
        ef._attach_live([live, done, later], states)
        self.assertEqual(live['live_pts'], 18.0)          # 8 scored + 20 * 0.5 still to come
        self.assertEqual(done['live_pts'], 31.0)
        self.assertEqual(later['live_pts'], 20.0)
        self.assertAlmostEqual(live['live_sd_factor'], 0.5 ** 0.5)
        self.assertEqual(done['live_sd_factor'], 0.0)
        tot, spread = ef._matchup_total([], [done], WEEK, [WEEK], self.slots, {})
        self.assertEqual((tot, spread), (31.0, 0.0))   # a finished game carries no doubt

    def test_espn_id(self):
        self.assertEqual(ef.espn_id('4430807'), 4430807)
        self.assertEqual(ef.espn_id('DST_12'), -16012)


class TestMatchupAdjust(unittest.TestCase):
    def tearDown(self):
        ef.set_matchup_adjuster(None)

    def test_adjusts_this_weeks_projection_only_for_graded_players(self):
        calls = []
        def adj(season, pos, opp):
            calls.append((pos, opp))
            return (-2.0, 'F') if pos == 'QB' else None
        ef.set_matchup_adjuster(adj)
        players = {p['id']: p for p in ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS)}
        qb = players[1]
        self.assertEqual((qb['espn_proj'], qb['proj'], qb['eff_proj'], qb['matchup_adj']), (20.0, 18.0, 18.0, -2.0))
        self.assertEqual(players[2]['eff_proj'], 15.0)
        self.assertEqual(players[2]['matchup_adj'], 0.0)
        # out and bye players are never graded
        self.assertNotIn(('WR', 14), calls)          # P12 (OUT) plays team 14
        self.assertNotIn(('WR', None), calls)        # P7 is on bye
        self.assertEqual(players[12]['eff_proj'], 0.0)
        self.assertEqual(players[7]['eff_proj'], 0.0)

    def test_free_agent_gets_the_same_adjustment(self):
        ef.set_matchup_adjuster(lambda season, pos, opp: (-0.9, 'F') if pos == 'WR' else None)
        f = TestEspnFantasy.fa(None, 50, 3, {WEEK: 10.0})
        self.assertEqual((f['espn_proj'], f['eff_proj'], f['matchup_adj']), (10.0, 9.1, -0.9))

    def test_a_failing_adjuster_leaves_espn_projection(self):
        def boom(*a):
            raise RuntimeError('db down')
        ef.set_matchup_adjuster(boom)
        players = ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        self.assertEqual(players[0]['eff_proj'], 20.0)


class TestMarketAdjust(unittest.TestCase):
    """DraftKings implied totals vs ESPN's projected team points: QBs and D/STs only."""
    # QB P1 is on team 3 (facing 4); D/ST P8 is on team 9 (facing 10).
    MARKET = {'lines': {3: 27.0, 4: 20.0, 10: 15.0}, 'espn': {3: 24.0, 4: 21.0, 10: 21.0}}

    def tearDown(self):
        ef.set_matchup_adjuster(None)

    def test_qb_and_dst_move_by_the_gap(self):
        players = {p['id']: p for p in ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE,
                                                       NOW_MS, self.MARKET)}
        qb, dst = players[1], players[8]
        self.assertAlmostEqual(qb['market_adj'], round(0.7 * 20.0 * 3 / 24.0, 2))   # +1.75
        self.assertEqual((qb['espn_proj'], qb['eff_proj'], qb['market']), (20.0, 21.75, (27.0, 24.0)))
        self.assertAlmostEqual(dst['market_adj'], round(-0.13 * (15.0 - 21.0), 2))  # opponent 6 below ESPN: +0.78
        self.assertEqual(dst['market'], (15.0, 21.0))
        # Everyone else is untouched.
        self.assertEqual((players[2]['market_adj'], players[2]['eff_proj']), (0.0, 15.0))

    def test_stacks_with_the_f_matchup(self):
        ef.set_matchup_adjuster(lambda season, pos, opp: (-1.7, 'F') if pos == 'QB' else None)
        qb = ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS, self.MARKET)[0]
        self.assertAlmostEqual(qb['eff_proj'], 20.0 - 1.7 + 1.75)

    def test_no_line_or_no_market_leaves_espn(self):
        self.assertIsNone(ef._market_adj('QB', 20.0, 5, 6, self.MARKET))
        self.assertIsNone(ef._market_adj('RB', 15.0, 3, 4, self.MARKET))
        self.assertIsNone(ef._market_adj('QB', 20.0, 3, 4, None))
        self.assertEqual(ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS)[0]['eff_proj'], 20.0)

    def test_free_agent_dst(self):
        e = {'status': 'FREEAGENT', 'player': {'id': -16009, 'fullName': 'D/ST', 'defaultPositionId': 16,
             'proTeamId': 9, 'eligibleSlots': ELIG[16], 'stats': [{'seasonId': SEASON, 'scoringPeriodId': WEEK,
             'statSourceId': 1, 'statSplitTypeId': 1, 'appliedTotal': 6.0}]}}
        f = ef._fa_view(e, SEASON, WEEK, [WEEK], SCHEDULE, NOW_MS, self.MARKET)
        self.assertEqual((f['espn_proj'], f['market_adj'], f['market']), (6.0, 0.78, (15.0, 21.0)))
        self.assertAlmostEqual(f['eff_proj'], 6.78)


class TestPropsAdjust(unittest.TestCase):
    """DraftKings player lines move ESPN's projected stats part of the way."""
    # RB P2: ESPN projects 70 rush yds, 3 catches, 20 rec yds.
    STATS = {'24': 70.0, '53': 3.0, '42': 20.0}
    MARKET = {'lines': {}, 'espn': {}, 'props': {2: {'ryd': 60.5, 'rec': 2.5, 'wyd': 24.5}}}

    def tearDown(self):
        ef.set_prop_lines(None)
        ef._market_cache.clear()

    def roster(self):
        entries = roster()
        entries[1]['playerPoolEntry']['player']['stats'][0]['stats'] = dict(self.STATS)
        return entries

    def test_rb_moves_toward_the_lines(self):
        players = {p['id']: p for p in ef.parse_roster({'roster': {'entries': self.roster()}}, SEASON, WEEK, SCHEDULE,
                                                       NOW_MS, self.MARKET)}
        rb = players[2]
        want = 0.7 * 0.1 * (60.5 - 70) + 0.4 * 0.1 * (24.5 - 20) + 0.5 * 1.0 * (2.5 - 3)   # -0.665 + 0.18 - 0.25
        self.assertAlmostEqual(rb['props_adj'], round(want, 2))
        self.assertAlmostEqual(rb['eff_proj'], 15.0 + round(want, 2))
        self.assertEqual(rb['props'], [('ryd', 60.5, 70.0), ('wyd', 24.5, 20.0), ('rec', 2.5, 3.0)])
        self.assertEqual((players[4]['props_adj'], players[4]['props']), (0.0, None))   # no lines: untouched

    def test_out_player_and_missing_stats_are_left_alone(self):
        entries = self.roster()
        entries[1]['injuryStatus'] = 'OUT'
        rb = ef.parse_roster({'roster': {'entries': entries}}, SEASON, WEEK, SCHEDULE, NOW_MS, self.MARKET)[1]
        self.assertEqual((rb['props_adj'], rb['eff_proj']), (0.0, 0.0))
        rb = ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS, self.MARKET)[1]
        self.assertEqual((rb['props_adj'], rb['eff_proj']), (0.0, 15.0))      # ESPN gave no stat line

    def test_capped(self):
        market = {'props': {2: {'ryd': 200.5}}}
        rb = ef.parse_roster({'roster': {'entries': self.roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS, market)[1]
        self.assertEqual(rb['props_adj'], ef.PROP_CAP)

    def test_free_agent(self):
        e = {'status': 'FREEAGENT', 'player': dict(self.roster()[1]['playerPoolEntry']['player'])}
        f = ef._fa_view(e, SEASON, WEEK, [WEEK], SCHEDULE, NOW_MS, self.MARKET)
        self.assertAlmostEqual(f['eff_proj'], 15.0 + f['props_adj'])
        self.assertLess(f['props_adj'], 0)

    def test_context_without_team_lines(self):
        seen = []
        ef.set_prop_lines(lambda ids: seen.append(set(ids)) or {2: {'rec': 2.5}})
        ctx = ef._market_context(None, SEASON, WEEK, None, SCHEDULE)
        self.assertEqual(ctx['props'], {2: {'rec': 2.5}})
        self.assertTrue({'903', '904', '919'} <= seen[0])          # this week's games (other tests add more)
        ef.set_prop_lines(lambda ids: {})
        self.assertIsNone(ef._market_context(None, SEASON, WEEK, None, SCHEDULE))

    def test_card_text(self):
        import app
        p = {'props': [('ryd', 60.5, 70.0), ('rec', 2.5, 3.04)], 'props_adj': -0.92, 'espn_proj': 15.0}
        self.assertEqual(app._props_text(p), "DraftKings: 60.5 rush yds (ESPN 70), 2.5 catches (ESPN 3.0). These lines have "
                                             "beaten ESPN's stat projections this season, so -0.9 to ESPN's 15.0.")
        self.assertIn('in line with ESPN', app._props_text(dict(p, props_adj=0.01)))
        self.assertIsNone(app._props_text({'props': None}))
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)


EARLY = NOW_MS + 2 * 3600 * 1000            # a 1:00 game two hours out
LATE = EARLY + (3 * 60 + 25) * 60 * 1000    # the 4:25 game; its inactives land after 1:00 locks


class TestGameTime(unittest.TestCase):
    """Questionable starters whose news lands after other games lock."""

    def players(self, *entries):
        return {p['id']: p for p in ef.parse_roster({'roster': {'entries': list(entries)}}, SEASON, WEEK, SCHEDULE, NOW_MS)}

    def call(self, ps, now=NOW_MS, lineup=None):
        calls = ef.game_time_calls(list(ps.values()), now, lineup)
        return calls[0] if len(calls) == 1 else calls

    def test_move_to_flex_keeps_a_late_rb_able_to_cover(self):
        ps = self.players(
            entry(1, 3, 14.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),   # Q WR at WR, 4:25
            entry(2, 3, 10.0, 23, team=32, kickoff=EARLY),                       # WR in FLEX, 1:00
            entry(3, 2, 9.0, 20, team=33, kickoff=LATE),                         # bench RB, 4:25
            entry(4, 3, 8.0, 20, team=34, kickoff=EARLY))                        # bench WR, 1:00
        c = self.call(ps)
        self.assertIsNone(c['cover'])                 # at WR, only a WR could replace him, and that one's locked
        self.assertIs(c['move'], ps[2])
        self.assertIs(c['move_cover'], ps[3])
        self.assertEqual(c['move_by_ms'], EARLY)
        self.assertEqual(c['news_ms'], LATE - ef.INACTIVES_LEAD_MS)
        self.assertEqual(c['ev'], round(0.74 * 14.0 + 0.26 * 9.0, 1))
        self.assertIsNone(c['safer'])

    def test_late_bench_player_covers_directly(self):
        ps = self.players(
            entry(1, 3, 14.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),
            entry(5, 3, 7.0, 20, team=35, kickoff=LATE))
        c = self.call(ps)
        self.assertIs(c['cover'], ps[5])
        self.assertIsNone(c['via'])
        self.assertIsNone(c['move'])

    def test_late_starter_slides_over_for_a_late_rb(self):
        ps = self.players(
            entry(1, 3, 14.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),   # Q WR at WR
            entry(6, 3, 11.0, 23, team=36, kickoff=LATE),                        # late WR in FLEX
            entry(3, 2, 9.0, 20, team=33, kickoff=LATE))                         # late RB on the bench
        c = self.call(ps)
        self.assertIs(c['cover'], ps[3])
        self.assertIs(c['via'], ps[6])                # FLEX WR slides to WR, the RB takes FLEX

    def test_no_backup_names_a_safer_start(self):
        ps = self.players(
            entry(1, 3, 13.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),
            entry(4, 3, 11.0, 20, team=34, kickoff=EARLY))
        c = self.call(ps)
        self.assertIsNone(c['cover'])
        self.assertIsNone(c['move'])
        self.assertEqual(c['ev'], round(0.74 * 13.0, 1))
        self.assertIs(c['safer'], ps[4])              # 11.0 beats 0.74 x 13.0

    def test_settled_locked_healthy_or_benched_players_are_skipped(self):
        ps = self.players(
            entry(1, 3, 14.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),
            entry(7, 2, 12.0, 2, team=37, kickoff=LATE))
        self.assertEqual(self.call(ps, now=LATE - ef.INACTIVES_LEAD_MS + 1), [])   # inactives are out
        self.assertEqual(self.call(ps, lineup={7: 2}), [])                         # best lineup benches him
        self.assertEqual(len(ef.game_time_calls(list(ps.values()), NOW_MS)), 1)     # the healthy RB isn't a call

    def test_judged_against_the_recommended_lineup(self):
        ps = self.players(
            entry(1, 3, 14.0, 4, team=31, injury='QUESTIONABLE', kickoff=LATE),
            entry(5, 3, 7.0, 4, team=35, kickoff=LATE),       # starting now...
            entry(9, 3, 9.0, 20, team=39, kickoff=LATE))      # ...but this bench WR is the better start
        c = self.call(ps, lineup={1: 4, 9: 4})
        self.assertIs(c['cover'], ps[5])              # not P9, who the moves already start
        self.assertEqual(c['slot'], 4)

    def test_kickoff_soon(self):
        sched = {1: {'games': {WEEK: {'kickoff_ms': NOW_MS + 60 * 60 * 1000}}}}
        self.assertTrue(ef._kickoff_soon(sched, WEEK, NOW_MS))
        self.assertFalse(ef._kickoff_soon(sched, WEEK, NOW_MS - 3 * 3600 * 1000))
        self.assertFalse(ef._kickoff_soon(sched, WEEK + 1, NOW_MS))

    def test_free_agent_for_skips_waivers_and_started_games(self):
        def fa(pid, proj, status, team):
            return {'status': status, 'player': {
                'id': pid, 'fullName': f'F{pid}', 'defaultPositionId': 3, 'proTeamId': team,
                'eligibleSlots': ELIG[3], 'stats': [{'seasonId': SEASON, 'scoringPeriodId': WEEK,
                                                     'statSourceId': 1, 'statSplitTypeId': 1, 'appliedTotal': proj}]}}
        SCHEDULE[38] = {'abbrev': 'T38', 'games': {WEEK: {'kickoff_ms': EARLIER, 'opp': 2, 'home': True, 'game_id': '2'}}}
        pool = [fa(81, 12.0, 'WAIVERS', 5), fa(82, 11.0, 'FREEAGENT', 38), fa(83, 9.0, 'FREEAGENT', 5)]
        with mock.patch.object(ef, 'fetch_players', return_value=pool), \
                mock.patch.object(ef, 'pro_schedule', return_value=SCHEDULE), \
                mock.patch.object(ef, 'config', return_value={'cookies_for': {}}):
            self.assertEqual(ef.free_agent_for('1', SEASON, WEEK, 23, NOW_MS)['id'], 83)


class TestScout(unittest.TestCase):
    """The matchup section: position battles, the opponent's holes, swing players."""

    def setUp(self):
        self.slots = {int(k): v for k, v in SLOTS.items() if int(k) not in ef.BENCH_SLOTS}
        self.mine = ef.parse_roster({'roster': {'entries': roster()}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        theirs = roster()
        theirs[4]['injuryStatus'] = 'OUT'          # their WR P5 (12.0) is out but starting
        theirs[10]['playerPoolEntry']['player']['stats'][0]['appliedTotal'] = 9.5   # bench WR P11 would replace him
        self.theirs = ef.parse_roster({'roster': {'entries': theirs}}, SEASON, WEEK, SCHEDULE, NOW_MS)
        for ps in (self.mine, self.theirs):
            ef._attach_live(ps, {})
        self.dec = ef.build_decisions(self.mine, self.slots)
        self.opp_starters = [p for p in self.theirs if p['slot'] not in ef.BENCH_SLOTS]
        total = lambda lineup: ef._matchup_total(self.theirs, lineup, WEEK, [WEEK], self.slots, {})
        self.my_pts, self.my_sd = ef._matchup_total(self.mine, self.dec['starters_best'], WEEK, [WEEK], self.slots, {})
        self.o_pts, self.o_sd = total(self.opp_starters)
        self.sc = ef.scout(self.dec, self.theirs, self.opp_starters, self.slots, total,
                           self.my_pts, self.my_sd, self.o_pts, self.o_sd)

    def test_battles_pair_every_starting_slot(self):
        self.assertEqual(len(self.sc['battles']), sum(self.slots.values()))
        qb = self.sc['battles'][0]
        self.assertEqual(qb['label'], 'QB')
        self.assertEqual((qb['mine']['id'], qb['theirs']['id']), (1, 1))
        for b in self.sc['battles']:
            if b['mine'] and b['theirs']:
                self.assertIn(b['slot'], b['mine']['eligible'])
                self.assertIn(b['slot'], b['theirs']['eligible'])

    def test_their_out_starter_is_a_hole_and_fixing_it_lowers_your_chance(self):
        holes = {h['out']['id']: h for h in self.sc['holes']}
        self.assertIn(5, holes)
        self.assertIsNotNone(holes[5]['in'])
        self.assertLess(self.sc['win_if_fixed'], self.sc['win'])

    def test_swing_players_move_your_chance_the_right_way(self):
        self.assertEqual(len(self.sc['swing']), 3)
        levers = [w['lever'] for w in self.sc['swing']]
        self.assertEqual(levers, sorted(levers, reverse=True))
        for w in self.sc['swing']:
            if w['side'] == 'mine':
                self.assertGreater(w['win_boom'], self.sc['win'])
                self.assertLess(w['win_bust'], self.sc['win'])
            else:
                self.assertLess(w['win_boom'], self.sc['win'])
                self.assertGreater(w['win_bust'], self.sc['win'])
            self.assertGreaterEqual(w['bust'], 0.0)

    def test_players_left_counts_only_games_not_over(self):
        ps = [dict(p) for p in self.dec['starters_best'][:3]]
        ps[0].update(game_state='post', actual=20.0, live_pts=20.0)
        ps[1].update(game_state='in', actual=4.0, live_pts=10.0)
        n, pts = ef._left(ps)
        self.assertEqual(n, 2)
        self.assertEqual(pts, round(6.0 + ps[2]['live_pts'], 1))


class TestPlayerCardRows(unittest.TestCase):
    """Usage and DraftKings line rows on the start/sit player card."""

    @classmethod
    def tearDownClass(cls):
        # Importing app registers its stats-warehouse hooks; keep other tests on ESPN alone.
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)

    @staticmethod
    def game(tgt=0, deep=0, rz_tgt=0, car=0, rz=0, att=0, team_tgt=30, team_car=25):
        return {'targets': tgt, 'deep_tgt': deep, 'rz_tgt': rz_tgt, 'rush_att': car, 'rz_rush': rz,
                'pass_att': att, 'team_targets': team_tgt, 'team_rushes': team_car}

    def test_usage_summary_windows_and_shares(self):
        import nfl_stats_db
        games = [self.game(tgt=9, deep=2, rz_tgt=1), self.game(tgt=6), self.game(tgt=6), self.game(tgt=3, team_tgt=40)]
        u = nfl_stats_db.usage_summary(games)
        self.assertEqual((u['recent']['games'], u['recent']['targets']), (3, 21))
        self.assertAlmostEqual(u['recent']['tgt_share'], 21 / 90)
        self.assertAlmostEqual(u['season']['tgt_share'], 24 / 130)
        self.assertEqual(nfl_stats_db.usage_summary([]), {'recent': None, 'season': None})

    def test_usage_text(self):
        import app, nfl_stats_db
        wr = nfl_stats_db.usage_summary([self.game(tgt=9, deep=2, rz_tgt=1)] * 3 + [self.game(tgt=3)])
        self.assertEqual(app._usage_text('WR', 'DAL', wr),
                         '30% of DAL targets in his last 3 games (season 25%), with 6 deep and 3 inside the 20.')
        rb = nfl_stats_db.usage_summary([self.game(tgt=3, car=15, rz=1)])
        self.assertEqual(app._usage_text('RB', 'LAR', rb),
                         '60% of LAR carries and 10% of targets in his last game, with 1 carry inside the 20.')
        qb = nfl_stats_db.usage_summary([self.game(att=33, car=4)] * 2)
        self.assertEqual(app._usage_text('QB', 'BUF', qb), '33 passes and 4 runs a game over his last 2 games.')
        self.assertIsNone(app._usage_text('K', 'BUF', qb))
        self.assertIsNone(app._usage_text('WR', 'BUF', nfl_stats_db.usage_summary([])))

    def test_lead_back_named_when_he_out_carries(self):
        import app, nfl_stats_db
        g = lambda pid, gid, car: dict(self.game(car=car, team_car=20), pid=pid, gid=gid, tid=14)
        usage = {'players': {'1': [g('1', 'a', 4), g('1', 'b', 6)]},
                 'by_game': {'a': [g('1', 'a', 4), g('2', 'a', 14), g('3', 'a', 2)],
                             'b': [g('1', 'b', 6), g('2', 'b', 12), g('3', 'b', 2)]},
                 'names': {'2': 'Blake Corum'}}
        lead = nfl_stats_db.top_teammate(usage, 1)
        self.assertEqual(lead, ('Blake Corum', 26 / 40))
        text = app._usage_text('RB', 'LAR', nfl_stats_db.usage_summary(usage['players']['1']), lead)
        self.assertTrue(text.endswith('Blake Corum had 65% of the carries.'), text)
        # The lead back himself gets no mention.
        self.assertNotIn('had', app._usage_text('RB', 'LAR', nfl_stats_db.usage_summary(usage['players']['1']),
                                                ('Someone', 0.1)))

    def test_miss_breakdown(self):
        proj = {'23': 14.2, '58': 4.8, '53': 3.6, '24': 61, '42': 28, '25': 0.6, '43': 0.1}
        act = {'23': 4, '58': 2, '53': 1, '24': 11, '42': 4}
        w = ef.miss_breakdown('RB', proj, act, 16.0, 2.5)
        self.assertEqual(w['parts'], [['vol', '4 carries, 2 targets (ESPN expected 14 and 5)'],
                                      ['got', '15 yards'], ['td', 'no TD']])
        self.assertEqual(w['driver'], 'vol')
        # Close to the projection: nothing singled out.
        self.assertIsNone(ef.miss_breakdown('RB', proj, proj, 16.0, 15.0)['driver'])
        # A QB undone by interceptions.
        qb_p = {'0': 34, '1': 22, '3': 240, '4': 1.6, '20': 0.7, '23': 3, '24': 12}
        qb_a = {'0': 33, '1': 21, '3': 235, '4': 1, '20': 3, '23': 3, '24': 10}
        w = ef.miss_breakdown('QB', qb_p, qb_a, 17.0, 6.8)
        self.assertEqual((w['parts'][0][1], w['parts'][-1], w['driver']),
                         ('33 passes, 3 runs (ESPN expected 34 and 3)', ['to', '3 INTs'], 'to'))
        self.assertIsNone(ef.miss_breakdown('QB', {}, qb_a, 17.0, 6.8))

    def test_kicker_breakdown(self):
        proj = {'83': 2.1, '84': 2.3, '86': 2.5, '87': 2.6}
        act = {'83': 0, '84': 1, '85': 1, '87': 1, '86': 1}
        kicks = {'fg': [(52, False)], 'rz': 0, 'td': 1}
        w = ef.miss_breakdown('K', proj, act, 9.9, 1.0, kicks, 'PIT')
        self.assertEqual(w['parts'], [['vol', '1 field goal try and 1 extra point (ESPN expected 2 and 3)'],
                                      ['got', 'missed from 52'], ['ctx', 'PIT scored 1 TD and never reached the red zone']])
        self.assertEqual(w['driver'], 'vol')
        kicks = {'fg': [(28, True), (22, True), (47, False)], 'rz': 5, 'td': 3}
        w = ef.miss_breakdown('K', proj, dict(act, **{'83': 2, '84': 3, '87': 3, '86': 2}), 9.9, 9.0, kicks, 'JAX')
        self.assertEqual(w['parts'][1:], [['got', 'made from 28 and 22, missed from 47, missed an extra point'],
                                          ['ctx', 'JAX scored 3 TDs and reached the red zone 5 times']])
        self.assertIsNone(w['driver'])
        # Without play-by-play, or when it's missing a kick, the box score's makes.
        self.assertEqual(ef.miss_breakdown('K', proj, act, 9.9, 1.0)['parts'][1], ['got', 'made 0 of 1'])
        short = {'fg': [(52, True), (53, True)], 'rz': 1, 'td': 2}
        w = ef.miss_breakdown('K', proj, {'83': 2, '84': 3, '87': 2, '86': 2}, 9.9, 12.0, short, 'WSH')
        self.assertEqual(w['parts'][1:], [['got', 'made 2 of 3'], ['ctx', 'WSH scored 2 TDs and reached the red zone once']])

    def test_dst_breakdown(self):
        proj = {'120': 26.7, '127': 317, '99': 2.1, '95': 0.7, '96': 0.4, '105': 0.16}
        act = {'120': 10, '127': 276, '99': 2, '95': 2, '96': 1}
        w = ef.miss_breakdown('D/ST', proj, act, 4.7, 13.0)
        self.assertEqual(w['parts'], [['pa', 'Allowed 10 points and 276 yards (ESPN expected 27 and 317)'],
                                      ['plays', '2 sacks, 2 INTs, 1 fumble recovery']])
        self.assertEqual(w['driver'], 'pa')
        self.assertEqual((ef._pa_points(0), ef._pa_points(14), ef._pa_points(46)), (5, 1, -5))
        self.assertEqual((ef._ya_points(99), ef._ya_points(350), ef._ya_points(600)), (5, -1, -7))
        quiet = ef.miss_breakdown('D/ST', proj, {'120': 31, '127': 410, '105': 1}, 4.7, 2.0)
        self.assertEqual(quiet['parts'][1:], [['plays', 'no sacks or takeaways'], ['td', '1 TD']])

    def test_line_text(self):
        import app
        self.assertEqual(app._line_text('LAR', {'spread': -3.5, 'total': 51.5, 'implied': 27.5}),
                         'DraftKings has LAR scoring 27.5 as 3.5-point favorites (total 51.5).')
        self.assertEqual(app._line_text('NYJ', {'spread': 0.0, 'total': 44.0, 'implied': 22.0}),
                         "DraftKings has NYJ scoring 22.0 in a pick'em (total 44).")



class TestGameFantasy(unittest.TestCase):
    """/api/fantasy/game: players in one game, yours and your opponent's, and the stakes."""

    @classmethod
    def tearDownClass(cls):
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)

    @staticmethod
    def pl(pid, name, pos, team_id, proj, actual=None, out=False):
        return {'id': pid, 'name': name, 'position': pos, 'pro_team_id': team_id, 'proj': proj, 'eff_proj': proj,
                'espn_proj': proj, 'lo': proj - 5, 'hi': proj + 5, 'actual': actual, 'out': out, 'injury_label': None,
                'live_pts': None, 'proj_stats': {'53': 5}, 'act_stats': {'53': 7}}

    def call(self, status, pool, leagues):
        import app
        game = {'status': status, 'away': {'id': 25, 'abbr': 'SF'}, 'home': {'id': 24, 'abbr': 'LAC'}}
        with mock.patch('nfl_game_detail.find_game', return_value=(game, 2026, 15)), \
             mock.patch.object(ef, 'game_players', return_value=pool), \
             mock.patch.object(ef, 'config', return_value={'leagues': ['1']}), \
             mock.patch.object(ef, 'load_all', return_value=(15, leagues)), \
             app.app.test_request_context():
            return app.api_fantasy_game('401').get_json()

    def test_tags_stakes_and_filtering(self):
        purdy, mccaffrey = self.pl(1, 'Brock Purdy', 'QB', 25, 22.7), self.pl(2, 'Christian McCaffrey', 'RB', 25, 21.4)
        herbert, backup = self.pl(3, 'Justin Herbert', 'QB', 24, 15.1), self.pl(4, 'Deep Backup', 'WR', 24, 0.5)
        hurt = self.pl(5, 'Hurt Guy', 'WR', 24, 9.0, out=True)
        bench_te = self.pl(6, 'Bench TE', 'TE', 24, 1.0)          # below the bar but on your bench: kept
        league = {'name': 'L1', 'team_name': 'Mine', 'players': [mccaffrey, bench_te], 'starters_now': [mccaffrey],
                  'opponent': {'name': 'Rival', 'players': [purdy], 'starter_ids': [1]}}
        d = self.call('Scheduled', [purdy, mccaffrey, herbert, backup, hurt], [league])
        self.assertEqual(d['state'], 'pre')
        self.assertEqual([p['name'] for p in d['players']], ['Brock Purdy', 'Christian McCaffrey', 'Justin Herbert', 'Bench TE'])
        tags = {p['name']: p['tags'] for p in d['players']}
        self.assertEqual(tags['Brock Purdy'], [{'who': 'opp', 'league': 'L1', 'starting': True}])
        self.assertEqual(tags['Bench TE'], [{'who': 'you', 'league': 'L1', 'starting': False}])
        st = d['stakes'][0]
        self.assertEqual(([p['name'] for p in st['you']], [p['name'] for p in st['opp_players']]),
                         (['Christian McCaffrey'], ['Brock Purdy']))
        self.assertIsNone(d['players'][0]['actual'])           # nothing to show before kickoff

    def test_final_sorts_by_points_and_explains_misses(self):
        a, b = self.pl(1, 'A', 'WR', 25, 10.0, actual=4.0), self.pl(2, 'B', 'WR', 24, 8.0, actual=20.0)
        with mock.patch.object(ef, 'miss_breakdown', return_value={'parts': [['vol', 'x']], 'driver': 'vol'}) as mb:
            d = self.call('Final', [a, b], [])
        self.assertEqual(d['state'], 'post')
        self.assertEqual([p['name'] for p in d['players']], ['B', 'A'])
        self.assertEqual(d['players'][0]['why']['driver'], 'vol')
        self.assertEqual(mb.call_count, 2)
        self.assertEqual(d['stakes'], [])

if __name__ == '__main__':
    unittest.main()
