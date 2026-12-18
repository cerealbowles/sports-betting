"""cfb_week_board: the CFB week page's cards and playoff strip, and the
postseason pieces of cfb_api they rely on."""
import unittest

import cfb_api
import cfb_week_board as cb


def row(abbr, group, w, l, order, pf=380.0, pa=224.0, home='7-0', away='3-2'):
    return {'abbr': abbr, 'name': abbr, 'group': group, 'w': w, 'l': l, 'otl': None, 'gp': w + l, 'pf': pf, 'pa': pa,
            'group_order': order, 'seed': 3, 'clincher': 'z', 'form': list('WWWLW'), 'streak': 'W3',
            'home': home, 'away': away, 'logo': ''}


ROWS = [row('BYU', 'Big 12', 10, 2, 1), row('IU', 'Big Ten', 11, 2, 0, pf=380, pa=207),
        row('ALA', 'SEC', 9, 3, 2, pf=400, pa=250), row('CIN', 'Big 12', 7, 5, 6, pf=300, pa=300)]
CTX = cb.team_context(ROWS)
LINES = {'IU': {'spread': -1.5, 'total': 44.5, 'implied': 23.0}, 'BYU': {'spread': 1.5, 'total': 44.5, 'implied': 21.5}}


def team(abbr, school, rank=99, conf='Big 12', score=None):
    return {'abbr': abbr, 'name': f'{school} Mascots', 'school': school, 'rank': rank, 'conference': conf,
            'logo_url': '', 'score': score, 'wins': 0, 'losses': 0}


def game(**kw):
    g = {'game_id': '1', 'status': 'Preview', 'game_time_utc': '2026-12-19T01:00Z', 'neutral': False,
         'note': 'College Football Playoff First Round Game',
         'away': team('IU', 'Indiana', 9, 'Big Ten'), 'home': team('BYU', 'BYU', 8)}
    g.update(kw)
    return g


class TestRoundName(unittest.TestCase):
    def test_names(self):
        self.assertEqual(cb.round_name('College Football Playoff First Round Game'), 'CFP first round')
        self.assertEqual(cb.round_name('College Football Playoff Quarterfinal at the Vrbo Fiesta Bowl'),
                         'CFP quarterfinal, Vrbo Fiesta Bowl')
        self.assertEqual(cb.round_name('College Football Playoff National Championship Presented by AT&T'),
                         'CFP national championship')
        self.assertEqual(cb.round_name('Union Home Mortgage Gasparilla Bowl'), 'Union Home Mortgage Gasparilla Bowl')
        self.assertIsNone(cb.round_name(None))


class TestCard(unittest.TestCase):
    def test_playoff_card(self):
        c = cb.card(game(), CTX, LINES, teams=len(ROWS))
        self.assertEqual(c['headline'], 'CFP first round: No. 9 Indiana at No. 8 BYU')
        self.assertEqual([t['badge'] for t in c['teams']], ['#9', '#8'])
        self.assertEqual([t['nick'] for t in c['teams']], ['Indiana', 'BYU'])
        self.assertEqual(c['dk'], 'IU -1.5 · O/U 44.5')
        self.assertTrue(c['cfp'])
        self.assertEqual(c['tags'], 'cfp conf:Big 12 conf:Big Ten top25')
        self.assertIn('Road / home', [r['label'] for r in c['tape']])
        self.assertTrue(all(t['playoffs'] is None for t in c['teams']))     # no NFL playoff odds
        self.assertTrue(all(0 < r['wa'] <= 100 for r in c['tape']))

    def test_bowl_at_neutral_site_drops_home_road(self):
        g = game(note='Union Home Mortgage Gasparilla Bowl', neutral=True,
                 away=team('CIN', 'Cincinnati'), home=team('ALA', 'Alabama', 12, 'SEC'))
        c = cb.card(g, CTX, {}, teams=len(ROWS))
        self.assertEqual(c['headline'], 'Union Home Mortgage Gasparilla Bowl: Cincinnati vs No. 12 Alabama')
        self.assertNotIn('Road / home', [r['label'] for r in c['tape']])
        self.assertFalse(c['cfp'])

    def test_regular_season_ranked_and_final(self):
        g = game(note=None)
        self.assertEqual(cb.card(g, CTX, {}, teams=4)['headline'], 'Top-10 matchup: No. 9 Indiana at No. 8 BYU')
        done = cb.card(game(status='Final', away=team('IU', 'Indiana', 9, score='27'), home=team('BYU', 'BYU', 8, score='20')),
                       CTX, LINES, teams=4)
        self.assertIsNone(done['headline'])
        self.assertEqual(done['result'], 'IU covered -1.5 · Over 44.5 by 2.5')
        self.assertEqual(done['round'], 'CFP first round')


class TestPlayoffStrip(unittest.TestCase):
    def test_games_and_byes(self):
        g = game()
        g['mc'] = cb.card(g, CTX, LINES, teams=4)
        bowl = game(note='Gasparilla Bowl')
        p = cb.playoff([bowl, g], [{'abbr': 'UTAH', 'school': 'Utah', 'rank': 4,
                                    'note': 'College Football Playoff Quarterfinal at the Vrbo Fiesta Bowl'}])
        self.assertEqual(len(p['games']), 1)
        self.assertEqual(p['games'][0]['round'], 'CFP first round')
        self.assertEqual([t['school'] for t in p['games'][0]['teams']], ['Indiana', 'BYU'])
        self.assertEqual(p['byes'][0]['round'], 'CFP quarterfinal, Vrbo Fiesta Bowl')
        self.assertIsNone(cb.playoff([bowl], []))


class TestPostseasonWeek(unittest.TestCase):
    def test_label_and_tbd(self):
        self.assertEqual(cfb_api.week_label(cfb_api.POSTSEASON_WEEK), 'Bowls & Playoff')
        self.assertEqual(cfb_api.week_label(15), 'Week 15')
        tbd = {'competitions': [{'competitors': [{'team': {'abbreviation': 'TBD', 'id': '-2'}},
                                                 {'team': {'abbreviation': 'UTAH', 'id': '254'}}]}]}
        set_ = {'competitions': [{'competitors': [{'team': {'abbreviation': 'IU', 'id': '84'}},
                                                  {'team': {'abbreviation': 'BYU', 'id': '252'}}]}]}
        self.assertTrue(cfb_api._is_tbd(tbd))
        self.assertFalse(cfb_api._is_tbd(set_))


if __name__ == '__main__':
    unittest.main()
