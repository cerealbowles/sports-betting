"""
nfl_props.py — DraftKings player prop lines for NFL games, from ESPN.

Source: ESPN's core odds API (provider 100 = DraftKings), free, no key. It
carries each over/under line with its opening and current number but no
prices, and keeps the last pregame line on finished games (every 2026 game
is still served). Entries come sorted by prop type id, so the full-game
yardage/receptions/interception lines are always in the first ~150 of a
game's ~700-1,800 entries.

What the 2026-12-17 backtest found (weeks 1-14 2026, players who played,
full PPR): the closing line beats ESPN's own stat projection on passing,
rushing and receiving yards; ties on receptions; ESPN is better on
touchdowns and interceptions thrown. Moving ESPN's stat projection toward
the line (espn_fantasy.PROP_SHARE) improved projections in all 14 weeks on
top of the F-matchup and team-total adjustments, most for RBs. As bets the
lines showed nothing (ESPN's side won 52.0%), and without prices there's no
way to check value, so this is a fantasy input only.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import shared_cache

URL = ('https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{id}'
       '/competitions/{id}/odds/100/propBets')
# ESPN prop type id -> stat. All "(incl. overtime)" full-game lines.
TYPES = {'8': 'pyd', '12': 'ryd', '13': 'wyd', '14': 'rec', '15': 'int'}
FIRST_N = 300           # entries to read per game; the types above sit in the first ~150
CACHE_TTL = 900
RETRY_AFTER = 120       # after a failed fetch, wait this long before asking ESPN again
_failed = {}            # event id -> time of the last failure


def parse(items):
    """{athlete id: {stat: line}} from ESPN propBets items. Each line comes
    twice (over and under); a stat whose entries disagree (an alternate line
    slipped in) is dropped rather than guessed."""
    seen = {}
    for i in items or []:
        stat = TYPES.get(str((i.get('type') or {}).get('id')))
        m = re.search(r'athletes/(\d+)', (i.get('athlete') or {}).get('$ref', ''))
        line = ((i.get('current') or {}).get('target') or {}).get('value')
        if stat and m and line is not None:
            seen.setdefault((int(m.group(1)), stat), set()).add(float(line))
    out = {}
    for (aid, stat), vals in seen.items():
        if len(vals) == 1:
            out.setdefault(aid, {})[stat] = vals.pop()
    return out


def game_lines(event_id):
    """{athlete id: {stat: line}} for one game, cached across workers. {}
    when ESPN has none (yet) or can't be reached."""
    key = f'nfl_props_{event_id}'
    hit = shared_cache.get(key, CACHE_TTL)
    if hit is not None:
        return {int(a): v for a, v in hit.items()}
    if time.time() - _failed.get(event_id, 0) < RETRY_AFTER:
        return {}
    try:
        r = requests.get(URL.format(id=event_id), params={'limit': FIRST_N}, timeout=10)
        if r.status_code == 404:
            out = {}
        else:
            r.raise_for_status()
            out = parse(r.json().get('items'))
    except (requests.RequestException, ValueError) as e:
        print(f'[nfl-props] {event_id}: {e.__class__.__name__}', flush=True)
        _failed[event_id] = time.time()
        return {}
    shared_cache.put(key, {str(a): v for a, v in out.items()})
    return out


def week_lines(event_ids):
    """{athlete id: {stat: line}} across these games, fetched in parallel."""
    ids = sorted({str(e) for e in event_ids if e})
    out = {}
    if not ids:
        return out
    with ThreadPoolExecutor(max_workers=min(8, len(ids))) as ex:
        for lines in ex.map(game_lines, ids):
            out.update(lines)
    return out
