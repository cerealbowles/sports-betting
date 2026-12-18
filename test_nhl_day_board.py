"""nhl_day_board: the NHL day page's cards, headlines and division races."""
import unittest

import nhl_day_board as nb


def row(abbr, group, w, l, otl, pts, gp, pf=110.0, pa=100.0, streak='W1', home='10-5-2', away='9-6-2'):
    return {'abbr': abbr, 'name': abbr, 'group': group, 'w': w, 'l': l, 'otl': otl, 'gp': gp, 'pf': pf, 'pa': pa,
            'pts': pts, 'form': list('WLWLW'), 'streak': streak, 'home': home, 'away': away, 'logo': ''}


ROWS = [row('CAR', 'Metropolitan', 26, 5, 3, 55, 34, pf=138, pa=70, home='13-2-2', away='13-3-1'),
        row('NYR', 'Metropolitan', 20, 10, 4, 44, 34), row('NJD', 'Metropolitan', 21, 11, 2, 44, 33),
        row('OTT', 'Atlantic', 22, 9, 5, 49, 36, streak='W5'), row('CHI', 'Central', 12, 20, 2, 26, 34, pf=90, pa=125)]
CTX = nb.team_context(ROWS)


def team(abbrev, name, rest=2, goalie=None, score=None):
    return {'abbrev': abbrev, 'name': name, 'rest_days': rest, 'goalie': {'name': goalie} if goalie else None,
            'score': score, 'logo_url': '', 'wins': 0, 'losses': 0}


def game(**kw):
    g = {'game_id': '1', 'status': 'Preview', 'game_time_utc': '2026-12-19T00:00Z',
         'away': team('NYR', 'New York Rangers', goalie='Igor Shesterkin'),
         'home': team('CAR', 'Carolina Hurricanes', goalie='Frederik Andersen'),
         'odds': {'home_best': -180, 'away_best': 150, 'home_implied': 0.62, 'away_implied': 0.38, 'total_line': 5.5}}
    g.update(kw)
    return g


class TestContext(unittest.TestCase):
    def test_division_place_by_points_then_games(self):
        self.assertEqual(CTX['CAR']['place'], '1st Metropolitan')
        self.assertEqual(CTX['NJD']['place'], '2nd Metropolitan')     # 44 pts in 33 GP beats 44 in 34
        self.assertEqual(CTX['NYR']['place'], '3rd Metropolitan')
        self.assertEqual(CTX['CAR']['record'], '26–5–3')


class TestCard(unittest.TestCase):
    def test_pregame_card(self):
        probables = {'NYR': {'name': 'Jonathan Quick', 'status': 'Confirmed'},
                     'CAR': {'name': 'Frederik Andersen', 'status': 'Expected'}}
        c = nb.card(game(), CTX, probables, teams=len(ROWS))
        self.assertEqual(c['headline'], 'Metropolitan race: NYR 3rd, CAR 1st')
        self.assertEqual([t['implied'] for t in c['teams']], [38, 62])
        self.assertEqual((c['proj_label'], c['proj_suffix']), ('DK win', '%'))
        self.assertEqual(c['dk'], 'CAR -180 · O/U 5.5')
        self.assertEqual(c['goalies'], [{'abbr': 'NYR', 'name': 'Quick', 'note': 'confirmed, not usual starter Shesterkin'},
                                        {'abbr': 'CAR', 'name': 'Andersen', 'note': 'expected'}])
        labels = [r['label'] for r in c['tape']]
        self.assertEqual(labels, ['Goals for', 'Goals against', 'Road / home'])
        gf = c['tape'][0]
        self.assertEqual((gf['a'], gf['b']), ('3.24', '4.06'))
        road = c['tape'][2]
        self.assertEqual((road['wa'], road['wb']), (53, 76))              # 9 of 17 road, 13 of 17 home

    def test_headlines(self):
        b2b = game(away=team('CHI', 'Chicago Blackhawks', rest=1), home=team('OTT', 'Ottawa Senators'))
        self.assertEqual(nb.card(b2b, CTX, {})['headline'], 'Blackhawks on the second night of a back-to-back')
        backup = game(away=team('CHI', 'Chicago Blackhawks', goalie='Spencer Knight'), home=team('OTT', 'Ottawa Senators'))
        self.assertEqual(nb.card(backup, CTX, {'CHI': {'name': 'Arvid Soderblom', 'status': 'Confirmed'}})['headline'],
                         'Arvid Soderblom in net for the Blackhawks, not Spencer Knight')
        streak = game(away=team('CHI', 'Chicago Blackhawks'), home=team('OTT', 'Ottawa Senators'))
        self.assertEqual(nb.card(streak, CTX, {})['headline'], 'Senators have won 5 straight')

    def test_final(self):
        g = game(status='Final', away=team('NYR', 'New York Rangers', score='4'), home=team('CAR', 'Carolina Hurricanes', score='2'))
        c = nb.card(g, CTX, {})
        self.assertEqual(c['result'], 'NYR won as a +150 underdog · Over 5.5 by 0.5')
        self.assertIsNone(c['headline'])
        self.assertIsNone(c['goalies'])
        self.assertIsNone(nb.result_text(dict(g, odds={})))


class TestRaces(unittest.TestCase):
    def test_closest_division_first(self):
        games = [{'away': {'abbrev': 'NYR'}, 'home': {'abbrev': 'CAR'}}]
        r = nb.races(ROWS, games)
        self.assertEqual(r[0]['name'], 'Metropolitan')                   # an 11-point lead; one-team divisions sort last
        metro = r[0]
        self.assertEqual([(t['abbr'], t['opp']) for t in metro['teams'][:3]], [('CAR', 'vs NYR'), ('NJD', None), ('NYR', 'at CAR')])


if __name__ == '__main__':
    unittest.main()
