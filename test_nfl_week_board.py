"""nfl_week_board: what the NFL week page's game cards say, and the
standings fix the division places rely on."""
import unittest
from unittest import mock

import nfl_week_board as wb
import standings_api


def row(abbr, group, w, l, order, pf=300.0, pa=250.0, seed=None, clincher=None, form='WWLWL', streak=None,
        home='5-1', away='4-2'):
    return {'abbr': abbr, 'name': abbr, 'group': group, 'w': w, 'l': l, 'otl': None, 'gp': w + l, 'pf': pf, 'pa': pa,
            'group_order': order, 'seed': seed, 'clincher': clincher, 'form': list(form), 'streak': streak,
            'home': home, 'away': away, 'logo': ''}


ROWS = [row('CHI', 'NFC North', 11, 2, 0, pf=357.5, pa=263.9, seed=2, streak='W8'),
        row('DET', 'NFC North', 10, 3, 1, pf=340, pa=280, seed=5),
        row('BUF', 'AFC East', 11, 2, 0, pf=390, pa=281, seed=1, clincher='z'),
        row('MIA', 'AFC East', 1, 12, 1, pf=201, pa=343, seed=16, clincher='e', streak='L8')]
FPI = {'CHI': {'div': 46.0, 'playoffs': 99.6}, 'DET': {'div': 23.0, 'playoffs': 96.0},
       'BUF': {'div': 100.0, 'playoffs': 100.0}, 'MIA': {'div': 0.0, 'playoffs': 0.0}}
CTX = wb.team_context(ROWS, FPI)


def team(abbr, name, score=None, injuries=None):
    return {'abbr': abbr, 'name': name, 'logo_url': '', 'score': score, 'wins': 0, 'losses': 0, 'injuries': injuries or []}


class TestContext(unittest.TestCase):
    def test_ranks_places_and_seeds(self):
        chi, mia = CTX['CHI'], CTX['MIA']
        self.assertEqual((chi['place'], chi['seed'], chi['ppg_rank'], chi['papg_rank']), ('1st NFC North', 2, 2, 1))
        self.assertEqual((mia['place'], mia['seed'], mia['ppg_rank'], mia['papg_rank']), ('2nd AFC East', None, 4, 4))
        self.assertEqual(chi['form'], list('LWLWW'))        # oldest first for drawing
        self.assertAlmostEqual(chi['ppg'], 27.5)

    def test_playoff_text(self):
        self.assertEqual(wb.playoff_text(CTX['BUF']), 'In the playoffs')
        self.assertEqual(wb.playoff_text(CTX['MIA']), 'Eliminated')
        self.assertEqual(wb.playoff_text(CTX['CHI']), 'Playoffs >99%')
        self.assertEqual(wb.playoff_text(CTX['DET']), 'Playoffs 96%')


class TestHeadline(unittest.TestCase):
    def test_division_race_first(self):
        h = wb.headline(team('DET', 'Detroit Lions'), team('CHI', 'Chicago Bears'), CTX['DET'], CTX['CHI'])
        self.assertEqual(h, 'NFC North race: DET 23%, CHI 46% to win it')

    def test_two_playoff_teams_same_record(self):
        h = wb.headline(team('CHI', 'Chicago Bears'), team('BUF', 'Buffalo Bills'), CTX['CHI'], CTX['BUF'])
        self.assertEqual(h, 'Two playoff teams at 11–2')

    def test_streak_then_mismatch(self):
        h = wb.headline(team('MIA', 'Miami Dolphins'), team('BUF', 'Buffalo Bills'), CTX['MIA'], CTX['BUF'])
        self.assertEqual(h, 'Dolphins have lost 8 straight')
        quiet = dict(CTX['MIA'], streak='L1')
        self.assertEqual(wb.headline(team('MIA', 'Miami Dolphins'), team('BUF', 'Buffalo Bills'), quiet, CTX['BUF']),
                         'The 1–12 Dolphins visit the 11–2 Bills')

    def test_none_without_context(self):
        self.assertIsNone(wb.headline(team('X', 'X'), team('Y', 'Y'), None, CTX['BUF']))


class TestLines(unittest.TestCase):
    LINES = {'CHI': {'spread': 3.0, 'total': 56.5, 'implied': 26.75}, 'BUF': {'spread': -3.0, 'total': 56.5, 'implied': 29.75}}

    def test_pregame_line(self):
        text, implied = wb.line_text(team('CHI', 'Bears'), team('BUF', 'Bills'), self.LINES)
        self.assertEqual(text, 'BUF -3 · O/U 56.5')
        self.assertEqual(implied, {'CHI': 26.75, 'BUF': 29.75})
        self.assertEqual(wb.line_text(team('CHI', 'Bears'), team('BUF', 'Bills'), {}), (None, {}))

    def test_results(self):
        r = lambda a, h: wb.result_text(team('CHI', 'Bears', a), team('BUF', 'Bills', h), self.LINES)
        self.assertEqual(r('20', '27'), 'BUF covered -3 · Under 56.5 by 9.5')
        self.assertEqual(r('31', '30'), 'CHI covered +3 · Over 56.5 by 4.5')
        self.assertEqual(r('24', '27'), 'Push at BUF -3 · Under 56.5 by 5.5')
        self.assertIsNone(r(None, '27'))


class TestCard(unittest.TestCase):
    def test_pregame_card(self):
        g = {'status': 'Preview', 'away': team('CHI', 'Chicago Bears'),
             'home': team('BUF', 'Buffalo Bills', injuries=[
                 {'name': 'Marvin Harrison Jr.', 'pos': 'WR', 'status': 'Questionable'},
                 {'name': 'Dalton Kincaid', 'pos': 'TE', 'status': 'Out'},
                 {'name': 'Some Linebacker', 'pos': 'LB', 'status': 'Out'}]),
             'weather': {'temp': 30.2, 'gust_mph': 16, 'precip_pct': 20}}
        c = wb.card(g, CTX, TestLines.LINES)
        self.assertEqual(c['dk'], 'BUF -3 · O/U 56.5')
        self.assertEqual(c['weather'], '30°, gusts 16 mph')
        self.assertEqual(c['teams'][1]['injuries'], 'Kincaid (TE) out, Harrison (WR) Q')
        self.assertEqual([t['label'] for t in c['tape']], ['Scoring', 'Allowed', 'Road / home'])
        scoring, allowed, road = c['tape']
        self.assertEqual((scoring['a'], scoring['b'], scoring['edge']), ('27.5', '30.0', 'b'))
        self.assertEqual((allowed['ra'], allowed['edge'], allowed['wa']), ('1st', 'a', 100))   # fewest allowed: longest bar
        self.assertEqual((road['a'], road['b'], road['wa'], road['wb']), ('4–2', '5–1', 67, 83))
        self.assertIsNone(c['result'])

    def test_final_card_has_result_not_weather(self):
        g = {'status': 'Final', 'away': team('CHI', 'Chicago Bears', '20'), 'home': team('BUF', 'Buffalo Bills', '27'),
             'weather': {'temp': 30}}
        c = wb.card(g, CTX, TestLines.LINES, dome=True)
        self.assertEqual((c['result'], c['weather'], c['headline']), ('BUF covered -3 · Under 56.5 by 9.5', None, None))
        self.assertEqual([t['score'] for t in c['teams']], [20, 27])

    def test_weather(self):
        self.assertEqual(wb.weather_text({'temp': 40}, True), 'Indoors')
        self.assertEqual(wb.weather_text({'temp': 40, 'gust_mph': 8, 'precip_pct': 60}, False), '40°, 60% rain')
        self.assertIsNone(wb.weather_text(None, False))


class TestRaces(unittest.TestCase):
    def test_open_divisions_with_opponents(self):
        games = [{'away': {'abbr': 'CHI'}, 'home': {'abbr': 'BUF'}}]
        races = wb.races(ROWS, FPI, games)
        self.assertEqual([r['name'] for r in races], ['NFC North'])               # AFC East is decided
        self.assertEqual([(t['abbr'], t['opp']) for t in races[0]['teams']], [('CHI', 'at BUF'), ('DET', None)])


class TestDivisionOrder(unittest.TestCase):
    def test_record_beats_espn_order_and_ties_keep_it(self):
        rows = [row('MIA', 'AFC East', 1, 12, 0), row('BUF', 'AFC East', 11, 2, 1),
                row('NE', 'AFC East', 7, 6, 2), row('NYJ', 'AFC East', 7, 6, 3)]
        standings_api._order_divisions(rows)
        self.assertEqual([r['abbr'] for r in sorted(rows, key=lambda r: r['group_order'])], ['BUF', 'NE', 'NYJ', 'MIA'])


class TestFantasyWeek(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        import espn_fantasy as ef
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)

    def test_groups_starters_by_game(self):
        import app
        import espn_fantasy as ef

        def pl(pid, name, game, proj, out=False):
            return {'id': pid, 'name': name, 'position': 'WR', 'team': 'CHI', 'game_id': game, 'proj': proj,
                    'out': out, 'actual': None, 'locked': False}
        mine = [pl(1, 'DJ Moore', '401', 12.0), pl(2, 'Bench Guy', '401', 3.0)]
        theirs = [pl(3, 'Josh Allen', '401', 22.0), pl(4, 'Other', '402', 8.0, out=True)]
        lg = {'name': 'L', 'players': mine, 'starters_now': [mine[0]],
              'opponent': {'players': theirs, 'starter_ids': [3, 4]}}
        with mock.patch.object(ef, 'config', return_value={'leagues': ['1']}), \
                mock.patch.object(ef, 'load_all', return_value=(15, [lg, dict(lg, name='L2')])):
            d = app.app.test_client().get('/api/fantasy/week?season=2026&week=15').get_json()
        g = d['games']
        self.assertEqual([p['name'] for p in g['401']['you']], ['DJ Moore'])       # bench left out, two leagues once
        self.assertEqual([p['name'] for p in g['401']['opp']], ['Josh Allen'])
        self.assertTrue(g['402']['opp'][0]['out'])



class TestScoresRedirect(unittest.TestCase):
    """'/' (the Scores tab) opens the last sport's schedule."""

    @classmethod
    def tearDownClass(cls):
        import espn_fantasy as ef
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)

    def go(self, cookie=None):
        import app
        c = app.app.test_client()
        if cookie:
            c.set_cookie('last_sport', cookie)
        with mock.patch.object(app, 'in_season', side_effect=lambda sp: sp != 'MLB'), \
                mock.patch.object(app, '_refresh_hub_in_background') as warm:
            r = c.get('/')
        self.assertTrue(warm.called)
        return r.status_code, r.headers['Location']

    def test_last_sport_in_season(self):
        self.assertEqual(self.go('NBA'), (302, '/nba'))

    def test_default_and_out_of_season_fall_back_to_nfl(self):
        self.assertEqual(self.go(), (302, '/nfl'))
        self.assertEqual(self.go('MLB'), (302, '/nfl'))
        self.assertEqual(self.go('XYZ'), (302, '/nfl'))


class TestSimulationsRetired(unittest.TestCase):
    def test_old_links_redirect(self):
        import app
        c = app.app.test_client()
        self.assertEqual(c.get('/nfl/simulations').headers['Location'], '/nfl/lineup')
        self.assertEqual(c.get('/nfl/simulations/401873124').headers['Location'], '/nfl/game/401873124')
        import espn_fantasy as ef
        for hook in (ef.set_matchup_adjuster, ef.set_kicking_context, ef.set_market_lines, ef.set_prop_lines):
            hook(None)

if __name__ == '__main__':
    unittest.main()
