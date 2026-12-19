"""
wcbb_api.py — Women's college basketball (NCAA Division I) from ESPN's
public scoreboard: one day's games in the same dict shape the other
sports' schedule builders use, so the day page's cards render them the
same way. Display only: no model, no stored predictions; DraftKings' line
comes straight off the scoreboard (posted mostly for the bigger games).
"""
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from dt_fmt import fmt as _fmt

SCOREBOARD = 'https://site.api.espn.com/apis/site/v2/sports/basketball/womens-college-basketball/scoreboard'
D1_GROUP = 50
_TTL = 120
_ET = ZoneInfo('America/New_York')
_cache = {}


def _get(params, key):
    hit = _cache.get(key)
    if hit and time.time() - hit[1] < _TTL:
        return hit[0]
    try:
        r = requests.get(SCOREBOARD, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError):
        return hit[0] if hit else None
    _cache[key] = (data, time.time())
    return data


def _scoreboard(date_str):
    return _get({'groups': D1_GROUP, 'limit': 400, 'dates': date_str.replace('-', '')}, f'wcbb_{date_str}')


def get_season_phase():
    """'preseason' / 'regular' / 'postseason' / 'offseason', or None."""
    data = _get({'groups': D1_GROUP, 'limit': 1}, 'wcbb_phase')
    try:
        season = data['leagues'][0]['season']
        t = season['type']['type']
    except (KeyError, IndexError, TypeError):
        return None
    start, end, today = (season.get('startDate') or '')[:10], (season.get('endDate') or '')[:10], datetime.now(_ET).strftime('%Y-%m-%d')
    if t == 4 or (start and end and not start <= today <= end):
        return 'offseason'
    return {1: 'preseason', 2: 'regular', 3: 'postseason'}.get(t)


def _record(competitor, kind):
    for r in competitor.get('records') or []:
        if r.get('type') == kind:
            return r.get('summary')
    return None


def _wl(summary):
    try:
        w, l = (int(x) for x in (summary or '').split('-')[:2])
        return w, l
    except ValueError:
        return 0, 0


def _status(comp):
    state = ((comp.get('status') or {}).get('type') or {}).get('state')
    return {'in': 'Live', 'post': 'Final'}.get(state, 'Preview')


def _team(c):
    t = c.get('team') or {}
    w, l = _wl(_record(c, 'total'))
    try:
        rank = int((c.get('curatedRank') or {}).get('current', 99))
    except (TypeError, ValueError):
        rank = 99
    return {'id': t.get('id'), 'name': t.get('displayName', ''), 'school': t.get('location') or t.get('shortDisplayName') or '',
            'abbr': t.get('abbreviation', ''), 'abbrev': t.get('abbreviation', ''), 'logo_url': t.get('logo', ''),
            'wins': w, 'losses': l, 'rank': rank, 'conference_id': t.get('conferenceId'),
            'home_record': _record(c, 'home'), 'road_record': _record(c, 'road'), 'conf_record': _record(c, 'vsconf'),
            'score': c.get('score'), 'side': c.get('homeAway'), 'form': [], 'injuries': []}


def _game(event):
    comp = (event.get('competitions') or [{}])[0]
    teams = {c.get('homeAway'): _team(c) for c in comp.get('competitors', [])}
    status = _status(comp)
    o = next((x for x in comp.get('odds') or [] if (x.get('provider') or {}).get('id') == '100'), None) or {}
    odds = {'home_spread': o.get('spread'), 'total_line': o.get('overUnder')} if o.get('spread') is not None else {}
    detail = ((comp.get('status') or {}).get('type') or {}).get('detail')     # '12:34 - 2nd Half'; shortDetail drops 'Half'
    return {'game_id': event.get('id'), 'game_key': event.get('id'), 'game_time_utc': event.get('date', ''),
            'status': status, 'sport': 'WCBB', 'venue': (comp.get('venue') or {}).get('fullName', ''),
            'neutral': bool(comp.get('neutralSite')), 'conference_game': bool(comp.get('conferenceCompetition')),
            'away': teams.get('away', {}), 'home': teams.get('home', {}), 'odds': odds,
            'live_state': {'clock_text': detail} if status == 'Live' else None}


def build_schedule_context(target_date=None):
    """[{'date', 'date_display', 'games'}] for one ET day (default today), or []."""
    date_str = target_date or datetime.now(_ET).strftime('%Y-%m-%d')
    data = _scoreboard(date_str)
    games = [_game(e) for e in (data or {}).get('events', [])]
    if not games:
        return []
    games.sort(key=lambda g: g['game_time_utc'])
    return [{'date': date_str, 'date_display': _fmt(datetime.strptime(date_str, '%Y-%m-%d'), '%a, %b %-d'),
             'games': games}]


def get_live_game_states(date_str=None):
    """{game_key: {'status', 'away_score', 'home_score', 'live_state'}} for the
    day page's 30-second poll; same cached fetch as the page."""
    out = {}
    for d in build_schedule_context(date_str):
        for g in d['games']:
            out[g['game_key']] = {'status': g['status'], 'away_score': g['away'].get('score'),
                                  'home_score': g['home'].get('score'), 'live_state': g['live_state']}
    return out
