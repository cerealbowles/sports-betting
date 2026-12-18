"""hoops_day_board (NBA, CBB, WCBB day pages) and wcbb_api's scoreboard parsing."""
import unittest

import hoops_day_board as hb
import wcbb_api


def row(abbr, group, w, l, seed=None, pf=3270.0, pa=2981.0, gp=28, streak='W2', form='WW', home='11-3', away='12-2', pct=None):
    return {'abbr': abbr, 'name': abbr, 'group': group, 'w': w, 'l': l, 'otl': None, 'gp': gp, 'pf': pf, 'pa': pa,
            'group_order': 14, 'seed': seed, 'clincher': None, 'form': list(form), 'streak': streak,
            'home': home, 'away': away, 'pct': pct if pct is not None else w / (w + l), 'gb': '-' if seed == 1 else '2.0'}


NBA_ROWS = [row('SA', 'Western', 23, 5, seed=1), row('OKC', 'Western', 21, 7, seed=2, pf=3100, pa=2900),
            row('POR', 'Western', 16, 11, seed=7, pf=3069, pa=2975, streak='L3'),
            row('CHA', 'Eastern', 8, 17, seed=13, pf=2465, pa=2628, streak='L6')]
NBA_CTX = hb.team_context(NBA_ROWS, 'NBA')


def nba_team(abbr, name, rest=2, form=None, injuries=None, score=None):
    return {'abbr': abbr, 'name': name, 'rest_days': rest, 'form': form or [], 'injuries': injuries or [],
            'logo_url': '', 'score': score, 'wins': 0, 'losses': 0}


class TestNBA(unittest.TestCase):
    def test_card(self):
        g = {'game_id': '1', 'status': 'Preview', 'away': nba_team('OKC', 'Oklahoma City Thunder', form=list('WLWWW')),
             'home': nba_team('SA', 'San Antonio Spurs', injuries=[{'name': 'Victor Wembanyama', 'status': 'Questionable'},
                                                                   {'name': 'Bench Guy', 'status': 'Out'}])}
        lines = hb.lines_from_odds([dict(g, odds={'home_spread': -4.5, 'total_line': 231.5})])
        c = hb.card(g, NBA_CTX, lines, 'NBA', teams=len(NBA_ROWS))
        self.assertEqual(c['headline'], 'Two top-four seeds: the 2nd West Thunder at the 1st West Spurs')
        self.assertEqual([t['place'] for t in c['teams']], ['2nd West', '1st West'])
        self.assertEqual(c['teams'][0]['form'], list('WWWLW'))             # schedule form (newest first) reversed, longer than standings'
        self.assertEqual(c['teams'][1]['injuries'], 'Guy out, Wembanyama Q')
        self.assertEqual(c['dk'], 'SA -4.5 · O/U 231.5')
        self.assertEqual([t['implied'] for t in c['teams']], [113.5, 118.0])
        self.assertEqual([r['label'] for r in c['tape']], ['Points', 'Allowed', 'Road / home'])

    def test_back_to_back_and_streak(self):
        g = {'game_id': '2', 'status': 'Preview', 'away': nba_team('POR', 'Portland Trail Blazers', rest=1),
             'home': nba_team('CHA', 'Charlotte Hornets')}
        self.assertEqual(hb.card(g, NBA_CTX, {}, 'NBA', 4)['headline'], 'Trail Blazers on the second night of a back-to-back')
        g['away']['rest_days'] = 3
        self.assertEqual(hb.card(g, NBA_CTX, {}, 'NBA', 4)['headline'], 'Hornets have lost 6 straight')

    def test_races(self):
        r = hb.races(NBA_ROWS, [{'away': {'abbr': 'OKC'}, 'home': {'abbr': 'SA'}}])
        self.assertEqual([x['name'] for x in r], ['East', 'West'])
        west = r[1]['teams']
        self.assertEqual([(t['abbr'], t['seed'], t['opp']) for t in west], [('SA', 1, 'vs OKC'), ('OKC', 2, 'at SA'), ('POR', 7, None)])


COLLEGE_ROWS = [row('MD', 'Big Ten', 9, 3, pf=1006, pa=702, gp=12, streak='W1', form='', home='8-1', away='1-0'),
                row('UMBC', 'America East', 7, 5, pf=800, pa=790, gp=12, streak='L2', form='', home='5-0', away='2-4'),
                row('VAN', 'Southeastern', 11, 0, pf=1000, pa=683, gp=11, streak='W11', form='', home='8-0', away='3-0')]
COLLEGE_CTX = hb.team_context(COLLEGE_ROWS, 'WCBB')


def college(abbr, school, rank=99, conf_record=None, **kw):
    return {'abbr': abbr, 'name': f'{school} Mascots', 'school': school, 'rank': rank, 'conf_record': conf_record,
            'logo_url': '', 'score': None, 'wins': 0, 'losses': 0, 'form': [], 'injuries': [], **kw}


class TestCollege(unittest.TestCase):
    def test_ranked_home_team_with_streak_column(self):
        g = {'game_id': '3', 'status': 'Preview', 'neutral': False,
             'away': college('UMBC', 'UMBC', conf_record='0-0'), 'home': college('MD', 'Maryland', 19, conf_record='0-1')}
        c = hb.card(g, COLLEGE_CTX, {}, 'WCBB', teams=len(COLLEGE_ROWS))
        self.assertEqual(c['headline'], 'UMBC at No. 19 Maryland')
        self.assertEqual([t['badge'] for t in c['teams']], [None, '#19'])
        self.assertEqual([t['place'] for t in c['teams']], ['America East', 'Big Ten 0–1'])
        self.assertEqual(c['form_label'], 'Streak')
        self.assertEqual([t['streak'] for t in c['teams']], ['L2', 'W1'])
        self.assertEqual(c['tags'], 'conf:America East conf:Big Ten top25')

    def test_neutral_site_and_conference_names(self):
        g = {'game_id': '4', 'status': 'Preview', 'neutral': True, 'away': college('VAN', 'Vanderbilt', 4),
             'home': college('MD', 'Maryland', 19)}
        c = hb.card(g, COLLEGE_CTX, {}, 'WCBB', 3)
        self.assertEqual(c['headline'], 'Ranked matchup: No. 4 Vanderbilt vs No. 19 Maryland')
        self.assertEqual(c['teams'][0]['place'], 'SEC')
        self.assertNotIn('Road / home', [r['label'] for r in c['tape']])

    def test_cbb_conference_play(self):
        g = {'game_id': '5', 'status': 'Preview', 'conference_game': True,
             'away': college('UMBC', 'UMBC', conference='America East', conf_w=1, conf_l=0),
             'home': college('MD', 'Maryland', conference='America East', conf_w=0, conf_l=1)}
        c = hb.card(g, COLLEGE_CTX, {}, 'CBB', 3)
        self.assertEqual(c['headline'], 'America East play: UMBC at Maryland')
        self.assertEqual(c['teams'][0]['place'], 'America East 1–0')


class TestWcbbParse(unittest.TestCase):
    def test_event(self):
        ev = {'id': '401916042', 'date': '2026-12-18T16:00Z', 'competitions': [{
            'neutralSite': False, 'conferenceCompetition': False, 'venue': {'fullName': 'Xfinity Center'},
            'status': {'type': {'state': 'pre', 'shortDetail': '11:00 AM'}},
            'odds': [{'provider': {'id': '100'}, 'spread': -28.5, 'overUnder': 137.5}],
            'competitors': [
                {'homeAway': 'home', 'score': '0', 'curatedRank': {'current': 19},
                 'team': {'id': '120', 'abbreviation': 'MD', 'location': 'Maryland', 'displayName': 'Maryland Terrapins', 'logo': 'x'},
                 'records': [{'type': 'total', 'summary': '9-3'}, {'type': 'vsconf', 'summary': '0-1'}]},
                {'homeAway': 'away', 'score': '0', 'curatedRank': {'current': 99},
                 'team': {'id': '2378', 'abbreviation': 'UMBC', 'location': 'UMBC', 'displayName': 'UMBC Retrievers'},
                 'records': [{'type': 'total', 'summary': '7-5'}]}]}]}
        g = wcbb_api._game(ev)
        self.assertEqual((g['status'], g['game_key'], g['odds']), ('Preview', '401916042', {'home_spread': -28.5, 'total_line': 137.5}))
        self.assertEqual((g['home']['school'], g['home']['rank'], g['home']['wins'], g['home']['conf_record']), ('Maryland', 19, 9, '0-1'))
        self.assertEqual(hb.lines_from_odds([g])['UMBC'], {'spread': 28.5, 'total': 137.5, 'implied': 54.5})


if __name__ == '__main__':
    unittest.main()
