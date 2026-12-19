"""game_feed's football drives, live situation, win-probability swings and
post-game story, from small hand-built ESPN summaries."""
import unittest

import game_feed as gf


def _summary(state='post', home_score=9, away_score=10, spread=4.5, total=39.5, drives=None, current=None, wp=None):
    return {
        'header': {'competitions': [{
            'status': {'type': {'state': state, 'completed': state == 'post'}},
            'competitors': [
                {'homeAway': 'home', 'score': str(home_score), 'team': {'id': '17', 'abbreviation': 'NE', 'shortDisplayName': 'Patriots'}},
                {'homeAway': 'away', 'score': str(away_score), 'team': {'id': '16', 'abbreviation': 'MIN', 'shortDisplayName': 'Vikings'}},
            ]}]},
        'drives': {'previous': drives or [], 'current': current},
        'pickcenter': [{'spread': spread, 'overUnder': total}],
        'winprobability': wp or [],
        'article': {'headline': 'Patriots fall', 'links': {'web': {'href': 'http://www.espn.com/nfl/recap?gameId=1'}}},
    }


def _drive(team_id, start, end, result, did='d1'):
    return {'id': did, 'team': {'id': team_id}, 'displayResult': result, 'description': '5 plays, 40 yards, 2:30',
            'start': {'yardLine': start, 'text': 'x', 'period': {'number': 1}, 'clock': {'displayValue': '15:00'}},
            'end': {'yardLine': end, 'text': 'y'}, 'plays': []}


class TestDrives(unittest.TestCase):
    def test_progress_runs_from_own_goal_line_for_both_sides(self):
        # yardLine counts from the home goal line: the away team's 25 is 75.
        s = _summary(drives=[_drive('16', 75, 13, 'Downs', 'a'), _drive('17', 24, 71, 'Field Goal', 'b')])
        d = gf._espn_drives('NFL', s, gf._espn_teams(s))
        self.assertEqual((d[0]['team'], d[0]['start'], d[0]['end'], d[0]['kind']), ('MIN', 25, 87, 'downs'))
        self.assertEqual((d[1]['team'], d[1]['start'], d[1]['end'], d[1]['kind']), ('NE', 24, 71, 'fg'))

    def test_kinds(self):
        for result, kind in (('Touchdown', 'td'), ('Interception', 'to'), ('Fumble', 'to'), ('Punt', 'punt'),
                             ('Missed FG', 'miss'), ('End of Half', 'end'), ('Interception Touchdown', 'to')):
            self.assertEqual(gf._drive_kind(result), kind, result)

    def test_touchdown_drive_reaches_the_end_zone(self):
        s = _summary(drives=[_drive('17', 25, 99, 'Touchdown')])
        self.assertEqual(gf._espn_drives('NFL', s, gf._espn_teams(s))[0]['end'], 100)

    def test_not_football(self):
        s = _summary(drives=[_drive('17', 25, 60, 'Punt')])
        self.assertEqual(gf._espn_drives('NBA', s, gf._espn_teams(s)), [])


class TestSituation(unittest.TestCase):
    def test_live_down_distance_and_spot(self):
        play = {'text': '(Shotgun) T.DeVito sacked at NE 15 for -7 yards.',
                'end': {'down': 4, 'distance': 15, 'yardLine': 15, 'downDistanceText': '4th & 15 at NE 15', 'team': {'id': '17'}}}
        cur = dict(_drive('17', 3, 15, ''), displayResult=None, plays=[play])
        s = _summary(state='in', current=cur)
        sit = gf._espn_situation('NFL', s, gf._espn_teams(s))
        self.assertEqual((sit['team'], sit['down'], sit['spot'], sit['to_gain'], sit['drive_start']), ('NE', 4, 15, 30, 3))
        self.assertEqual(sit['last'], 'T.DeVito sacked at NE 15 for -7 yards.')
        self.assertFalse(sit['red_zone'])

    def test_none_once_final(self):
        s = _summary(state='post', current=_drive('17', 3, 15, 'Punt'))
        self.assertIsNone(gf._espn_situation('NFL', s, gf._espn_teams(s)))


class TestMoments(unittest.TestCase):
    def test_biggest_swings_in_game_order(self):
        plays = [{'id': str(i), 'text': f'(Shotgun) play {i}', 'period': 'Q4', 'clock': '1:00', 'team': None, 'score': '10–9'}
                 for i in range(5)]
        wp = [{'playId': str(i), 'homeWinPercentage': v} for i, v in enumerate([0.5, 0.52, 0.30, 0.33, 0.01])]
        m = gf._espn_moments('NFL', {'winprobability': wp}, plays)
        self.assertEqual([x['i'] for x in m], [2, 4])        # +0.03 is below the 5-point floor
        self.assertEqual(m[1]['text'], 'play 4')
        self.assertAlmostEqual(m[1]['swing'], -0.32)


class TestStory(unittest.TestCase):
    def story(self, **kw):
        s = _summary(**kw)
        return gf._espn_story('NFL', s, gf._espn_teams(s), None, [])

    def test_favorite_won_but_did_not_cover(self):
        st = self.story(home_score=9, away_score=10, spread=4.5)       # NE +4.5, MIN favored
        self.assertEqual(st['facts'][0], 'Vikings were 4.5-point favorites and won by 1; Patriots covered by 3.5.')
        self.assertEqual(st['facts'][1], '19 points against a 39.5 total: under by 20.5.')
        self.assertEqual(st['facts'][2], 'Vikings scored 10 (DraftKings expected 22), Patriots 9 (17.5).')
        self.assertEqual(st['href'], 'https://www.espn.com/nfl/recap?gameId=1')

    def test_underdog_won_outright(self):
        st = self.story(home_score=24, away_score=20, spread=3.0)      # NE +3
        self.assertEqual(st['facts'][0], 'Patriots won outright as 3-point underdogs.')

    def test_favorite_covered(self):
        st = self.story(home_score=31, away_score=10, spread=-7.0)
        self.assertEqual(st['facts'][0], 'Patriots were 7-point favorites and won by 21, covering by 14.')

    def test_push(self):
        st = self.story(home_score=17, away_score=10, spread=-7.0)
        self.assertEqual(st['facts'][0], 'Patriots won by exactly 7: a push against the spread.')

    def test_comeback_low_point(self):
        s = _summary(home_score=20, away_score=17, spread=-3.0)
        st = gf._espn_story('NFL', s, gf._espn_teams(s), {'points': [0.6, 0.12, 0.9]}, [])
        self.assertIn('Patriots won despite falling to a 12% chance.', st['facts'])

    def test_none_before_final(self):
        self.assertIsNone(self.story(state='in'))


class TestStatus(unittest.TestCase):
    def test_college_hoops_live(self):
        s = _summary(state='in', home_score=68, away_score=37)
        comp = s['header']['competitions'][0]
        comp['status']['type'].update(detail='12:34 - 2nd Half', shortDetail='12:34 - 2nd')
        comp['competitors'][0]['linescores'] = [{'displayValue': '46'}, {'displayValue': '22'}]
        comp['competitors'][1]['linescores'] = [{'displayValue': '20'}, {'displayValue': '17'}]
        st = gf._espn_status('CBB', s)
        self.assertEqual((st['state'], st['clock'], st['away'], st['home']), ('in', '12:34 - 2nd Half', 37, 68))
        self.assertEqual(st['periods'], [{'label': 'H1', 'away': 20, 'home': 46}, {'label': 'H2', 'away': 17, 'home': 22}])

    def test_pads_to_regulation_then_overtime(self):
        s = _summary(state='in')
        comp = s['header']['competitions'][0]
        comp['competitors'][0]['linescores'] = [{'displayValue': '30'}]
        self.assertEqual([p['label'] for p in gf._espn_status('NBA', s)['periods']], ['1', '2', '3', '4'])
        comp['competitors'][0]['linescores'] = [{'displayValue': '0'}] * 6
        self.assertEqual([p['label'] for p in gf._espn_status('NBA', s)['periods']][4:], ['OT', 'OT2'])
        comp['competitors'][0]['linescores'] = []
        self.assertEqual(gf._espn_status('NBA', s)['periods'], [])

    def test_hockey(self):
        pbp = {'gameState': 'LIVE', 'periodDescriptor': {'number': 2, 'periodType': 'REG'},
               'clock': {'timeRemaining': '13:48', 'inIntermission': False},
               'awayTeam': {'score': 1}, 'homeTeam': {'score': 3}}
        self.assertEqual(gf._nhl_status(pbp), {'state': 'in', 'clock': 'P2 · 13:48', 'away': 1, 'home': 3, 'periods': []})
        pbp['clock']['inIntermission'] = True
        self.assertEqual(gf._nhl_status(pbp)['clock'], 'P2 · INT')
        pbp.update(gameState='OFF', periodDescriptor={'number': 4, 'periodType': 'OT'})
        self.assertEqual((gf._nhl_status(pbp)['state'], gf._nhl_status(pbp)['clock']), ('post', 'Final/OT'))
        pbp['periodDescriptor'] = {'number': 3, 'periodType': 'REG'}
        self.assertEqual(gf._nhl_status(pbp)['clock'], 'Final')


if __name__ == '__main__':
    unittest.main()
