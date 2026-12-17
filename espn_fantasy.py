"""ESPN fantasy football: the user's own team in each of their leagues, ESPN's
weekly projections under that league's scoring, injury status, the best legal
lineup, and how sure each start/sit call is.

Why ESPN's projections and not this app's: a 2026 weeks 9-14 head-to-head
against actual results had ESPN's equal-or-better at every position (starters:
6.6 vs 6.8 pts mean miss, 61% vs 59% of start/sit pairs right) and blending
the two added nothing. This module's value is everything around the number:
your roster, injuries, matchup context, confidence, and alerts.

Config (.env, passed through docker-compose), one set per espn.com login:
  ESPN_LEAGUE_IDS  comma-separated league ids (one login can own several)
  ESPN_S2, ESPN_SWID  the espn.com login cookies; private leagues need both.
                      SWID also identifies which team in each league is yours.
  ESPN_LEAGUE_IDS_2, ESPN_S2_2, ESPN_SWID_2 ... _5  further logins.
Every team owned by ANY configured SWID shows up, so two logins in the same
league give two team cards from one league fetch.
"""
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

import shared_cache

API = 'https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}'
SCOREBOARD = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard'
PLAYER_URL = 'https://www.espn.com/nfl/player/_/id/{id}'
LEAGUE_URL = 'https://fantasy.espn.com/football/team?leagueId={league}&teamId={team}'

SLOT_LABELS = {0: 'QB', 2: 'RB', 3: 'RB/WR', 4: 'WR', 5: 'WR/TE', 6: 'TE', 7: 'OP',
               16: 'D/ST', 17: 'K', 20: 'Bench', 21: 'IR', 23: 'FLEX'}
STARTER_SLOT_ORDER = [0, 2, 3, 4, 5, 6, 23, 7, 16, 17]
BENCH_SLOTS = {20, 21}
POSITIONS = {1: 'QB', 2: 'RB', 3: 'WR', 4: 'TE', 5: 'K', 16: 'D/ST'}

# A player with one of these can't score this week: projected 0 regardless of
# what ESPN's projection says.
OUT_STATUSES = {'OUT', 'INJURY_RESERVE', 'SUSPENSION'}
INJURY_LABELS = {'QUESTIONABLE': 'Q', 'DOUBTFUL': 'D', 'OUT': 'Out', 'INJURY_RESERVE': 'IR',
                 'SUSPENSION': 'SUSP', 'DAY_TO_DAY': 'DTD'}

# Spread of actual PPR points around ESPN's projection, sd = a + b * proj, fit
# on 2026 weeks 1-14 (4,086 player-weeks projected 3+). Normal P(A beats B)
# from these was calibrated on 121k same-position pairs: stated 70-75% won
# 75% of the time, 50-55% won 53%, i.e. slightly conservative throughout.
SD_FIT = {'QB': (4.80, 0.187), 'RB': (2.70, 0.351), 'WR': (2.65, 0.416),
          'TE': (3.15, 0.332), 'K': (3.97, 0.086), 'D/ST': (4.73, 0.160)}
COIN_FLIP = 0.55   # below this a start/sit call is a coin flip

# NFL inactive lists come out 90 minutes before each kickoff; that's when a
# questionable starter's status is settled.
INACTIVES_LEAD_MS = 90 * 60 * 1000
# Players listed on the final injury report who ESPN projected for 5+ the
# week before, 2026 weeks 5-15: questionable played 51 of 69 (74%), doubtful
# 0 of 4 (kept a little above zero: 4 is too few to say never). Every one
# who sat had ESPN's projection zeroed before kickoff, so ESPN's status does
# catch inactives in time to swap.
PLAY_RATE = {'QUESTIONABLE': 0.74, 'DOUBTFUL': 0.1}

_cache = {}
_cache_lock = threading.Lock()
_TTL = {'league': 300, 'live': 45, 'schedule': 6 * 3600, 'season': 3600}


class LeagueError(Exception):
    """A league couldn't be loaded; the message is shown to the user."""


MAX_ACCOUNTS = 5


def _account(suffix):
    ids = [x.strip() for x in os.environ.get(f'ESPN_LEAGUE_IDS{suffix}', '').split(',') if x.strip()]
    s2 = os.environ.get(f'ESPN_S2{suffix}', '').strip()
    swid = os.environ.get(f'ESPN_SWID{suffix}', '').strip()
    if swid and not swid.startswith('{'):
        swid = '{' + swid + '}'
    cookies = {k: v for k, v in (('espn_s2', s2), ('SWID', swid)) if v}
    return {'leagues': ids, 'cookies': cookies, 'swid': swid.upper()}


def config():
    """{'leagues': [id, ...], 'swids': {SWID, ...}, 'cookies_for': {id: cookies}}
    across every configured login. A league listed by several logins is read
    with the first one's cookies (any member can see the whole league). No
    leagues means the feature isn't set up yet."""
    accounts = [_account(sfx) for sfx in [''] + [f'_{i}' for i in range(2, MAX_ACCOUNTS + 1)]]
    leagues, cookies_for = [], {}
    for a in accounts:
        for lid in a['leagues']:
            if lid not in cookies_for:
                leagues.append(lid)
                cookies_for[lid] = a['cookies']
    return {'leagues': leagues, 'swids': {a['swid'] for a in accounts if a['swid']},
            'cookies_for': cookies_for, 'logins': sum(1 for a in accounts if a['swid'])}


def _get(url, params, key, ttl, cookies=None, headers=None):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
    if hit and now - hit[1] < ttl:
        return hit[0]
    # Shared across gunicorn workers, so one worker's ESPN fetch serves all.
    shared = shared_cache.get('espn:' + key, ttl)
    if shared is not None:
        with _cache_lock:
            _cache[key] = (shared, now)
        return shared
    try:
        r = requests.get(url, params=params, cookies=cookies or None, headers=headers, timeout=15)
    except requests.RequestException as e:
        if hit:
            return hit[0]
        raise LeagueError(f"Couldn't reach ESPN ({e.__class__.__name__}).")
    if r.status_code in (401, 403):
        raise LeagueError('ESPN refused access. For a private league, set ESPN_S2 and ESPN_SWID '
                          'in .env from your espn.com cookies (they expire every few months).')
    if r.status_code == 404:
        raise LeagueError('ESPN has no such league for this season. Check ESPN_LEAGUE_IDS.')
    if r.status_code >= 400:
        if hit:
            return hit[0]
        raise LeagueError(f'ESPN returned an error ({r.status_code}).')
    data = r.json()
    with _cache_lock:
        _cache[key] = (data, now)
    shared_cache.put('espn:' + key, data)
    return data


def current_week(season):
    data = _get(API.format(season=season), None, f'season_{season}', _TTL['season'])
    return ((data or {}).get('currentScoringPeriod') or {}).get('id')


def pro_schedule(season):
    """{pro_team_id: {'abbrev', 'bye', 'games': {week: {'kickoff_ms', 'opp',
    'home', 'game_id'}}}} for every NFL team."""
    data = _get(API.format(season=season), {'view': 'proTeamSchedules_wl'},
                f'pro_sched_{season}', _TTL['schedule'])
    out = {}
    for t in ((data or {}).get('settings') or {}).get('proTeams', []):
        games = {}
        for wk, gs in (t.get('proGamesByScoringPeriod') or {}).items():
            for g in gs:
                home = g.get('homeProTeamId') == t['id']
                games[int(wk)] = {'kickoff_ms': g.get('date'), 'game_id': str(g.get('id')),
                                  'opp': g.get('awayProTeamId') if home else g.get('homeProTeamId'),
                                  'home': home}
        out[t['id']] = {'abbrev': t.get('abbrev'), 'bye': t.get('byeWeek'), 'games': games}
    return out


def fetch_league(league_id, season, week, cookies, ttl=None):
    params = [('view', v) for v in ('mTeam', 'mRoster', 'mSettings', 'mMatchupScore')]
    params.append(('scoringPeriodId', week))
    return _get(f"{API.format(season=season)}/segments/0/leagues/{league_id}", params,
                f'league_{season}_{league_id}_{week}', ttl or _TTL['league'], cookies)


def game_states(season, week):
    """{game_id: {'state': 'pre'|'in'|'post', 'label', 'frac_left'}} for the
    week's NFL games from ESPN's scoreboard (45s cache). frac_left is the
    share of regulation still to play, for pro-rating in-game projections."""
    try:
        data = _get(SCOREBOARD, {'seasontype': 2, 'week': week, 'dates': season},
                    f'scoreboard_{season}_{week}', _TTL['live'])
    except LeagueError:
        return {}
    out = {}
    for ev in (data or {}).get('events', []):
        st = ((ev.get('competitions') or [{}])[0].get('status') or ev.get('status') or {})
        typ = st.get('type') or {}
        state = typ.get('state', 'pre')
        period, clock = st.get('period') or 0, st.get('displayClock') or '0:00'
        frac = 1.0
        if state == 'post':
            frac = 0.0
        elif state == 'in':
            try:
                mins, secs = (int(x) for x in clock.split(':'))
            except ValueError:
                mins, secs = 0, 0
            if period > 4:
                frac = 0.03
            else:
                frac = max(0.0, (60 - ((period - 1) * 15 + (15 - mins - secs / 60))) / 60)
        label = typ.get('shortDetail') or typ.get('detail') or ''
        out[str(ev.get('id'))] = {'state': state, 'label': label, 'frac_left': round(frac, 3)}
    return out


def _attach_live(players, states):
    """Live points for this week: actual so far plus the projection pro-rated
    by time left; uncertainty shrinks the same way. Players whose game hasn't
    started keep their projection."""
    for p in players:
        st = states.get(str(p.get('game_id'))) or {'state': 'pre', 'label': '', 'frac_left': 1.0}
        actual = p.get('actual') or 0.0
        if p['out']:
            pts, f = 0.0, 0.0
        elif st['state'] == 'post':
            pts, f = actual, 0.0
        elif st['state'] == 'in':
            pts, f = actual + p['eff_proj'] * st['frac_left'], st['frac_left']
        else:
            pts, f = p['eff_proj'], 1.0
        p['game_state'], p['game_label'] = st['state'], st['label']
        p['live_pts'], p['live_sd_factor'] = round(pts, 1), math.sqrt(f)


def fetch_players(league_id, season, weeks, cookies, free_agents=False, ids=None, limit=150, period=None, ttl=None):
    """kona_player_info for this league (so appliedTotal uses its scoring),
    with ESPN's weekly projections and actual points for every week in
    `weeks`: free agents and waiver players (free_agents=True), the given
    player ids, or (neither) the most-rostered players league-wide."""
    flt = {'filterStatsForSplitTypeIds': {'value': [1]}, 'filterStatsForSourceIds': {'value': [0, 1]},
           'filterStatsForScoringPeriodIds': {'value': list(weeks)}, 'limit': limit,
           'sortPercOwned': {'sortPriority': 1, 'sortAsc': False}}
    if free_agents:
        flt['filterStatus'] = {'value': ['FREEAGENT', 'WAIVERS']}
    if ids:
        flt['filterIds'] = {'value': sorted(ids)}
    hdr = json.dumps({'players': flt}, sort_keys=True)
    data = _get(f"{API.format(season=season)}/segments/0/leagues/{league_id}",
                [('view', 'kona_player_info'), ('scoringPeriodId', period or weeks[-1])],
                f'players_{season}_{league_id}_{hdr}', ttl or _TTL['league'], cookies, {'X-Fantasy-Filter': hdr})
    return (data or {}).get('players', [])


def _read_players(season, week, ids=None, limit=700, ttl=None):
    """Players with this week's projection and actual stats: through your
    first league when one is configured (its scoring), else ESPN's public
    full-PPR defaults."""
    cfg = config()
    if cfg['leagues']:
        lid = cfg['leagues'][0]
        return fetch_players(lid, season, [week], cfg['cookies_for'].get(lid), ids=ids, limit=limit, period=week, ttl=ttl)
    flt = {'filterStatsForSplitTypeIds': {'value': [1]}, 'filterStatsForSourceIds': {'value': [0, 1]},
           'filterStatsForScoringPeriodIds': {'value': [week]}, 'limit': limit,
           'sortPercOwned': {'sortPriority': 1, 'sortAsc': False}}
    if ids:
        flt['filterIds'] = {'value': sorted(ids)}
    hdr = json.dumps({'players': flt}, sort_keys=True)
    data = _get(f"{API.format(season=season)}/segments/0/leaguedefaults/3",
                [('view', 'kona_player_info'), ('scoringPeriodId', week)],
                f'public_players_{season}_{week}_{hdr}', ttl or _TTL['league'], None, {'X-Fantasy-Filter': hdr})
    return (data or {}).get('players', [])


def game_players(season, week, team_ids, live=False):
    """Everyone fantasy-relevant on these pro teams this week (one NFL game),
    parsed exactly like a roster: projection with the same matchup and
    DraftKings adjustments, likely range, injury, actual points and, with
    live=True, live points from a 45-second read plus the pro-rated finish.
    Each also carries ESPN's projected and actual stat lines ('proj_stats',
    'act_stats') for game breakdowns. Drawn from the ~700 most-rostered
    players, so deep backups are left out."""
    team_ids = {int(t) for t in team_ids}
    schedule = pro_schedule(season)
    raw = [e.get('player') or {} for e in _read_players(season, week)]
    raw = [p for p in raw if p.get('proTeamId') in team_ids and p.get('defaultPositionId') in POSITIONS]
    if live and raw:
        fresh = {(e.get('player') or {}).get('id'): e.get('player') for e in
                 _read_players(season, week, ids=[p['id'] for p in raw], limit=len(raw) + 5, ttl=_TTL['live'])}
        raw = [fresh.get(p['id']) or p for p in raw]
    cfg = config()
    lid = cfg['leagues'][0] if cfg['leagues'] else None
    market = _market_context(lid, season, week, cfg['cookies_for'].get(lid) if lid else None, schedule)
    players = parse_roster({'roster': {'entries': [{'playerPoolEntry': {'player': p}} for p in raw]}},
                           season, week, schedule, time.time() * 1000, market)
    _attach_live(players, game_states(season, week) if live else {})
    by_id = {p['id']: p for p in raw}
    for p in players:
        r = by_id.get(p['id']) or {}
        p['proj_stats'] = (_week_entry(r, season, week, 1) or {}).get('stats')
        p['act_stats'] = (_week_entry(r, season, week, 0) or {}).get('stats')
    return players


def week_projections(season, week):
    """{ESPN player id: projected points} for `week`, for the ~700 most-
    rostered players: scored with your first league's settings when one is
    configured (so it matches Start/Sit), else ESPN's standard PPR. D/ST ids
    are ESPN's negative team ids (-16000 - team id)."""
    cfg = config()
    flt = {'filterStatsForSplitTypeIds': {'value': [1]}, 'filterStatsForSourceIds': {'value': [1]},
           'filterStatsForScoringPeriodIds': {'value': [week]}, 'limit': 700,
           'sortPercOwned': {'sortPriority': 1, 'sortAsc': False}}
    try:
        if cfg['leagues']:
            lid = cfg['leagues'][0]
            players = fetch_players(lid, season, [week], cfg['cookies_for'].get(lid), limit=700, period=week)
        else:
            hdr = json.dumps({'players': flt}, sort_keys=True)
            data = _get(f"{API.format(season=season)}/segments/0/leaguedefaults/3",
                        [('view', 'kona_player_info'), ('scoringPeriodId', week)],
                        f'public_proj_{season}_{week}', _TTL['league'], None, {'X-Fantasy-Filter': hdr})
            players = (data or {}).get('players', [])
    except LeagueError:
        return {}
    out = {}
    for e in players:
        pts = _week_points(e.get('player') or {}, season, week, 1)
        if pts is not None:
            out[e['player']['id']] = round(pts, 1)
    return out


def espn_id(pool_id):
    """This app's NFL pool id ('<athlete id>' or 'DST_<team id>') -> ESPN's."""
    pool_id = str(pool_id)
    if pool_id.startswith('DST_'):
        return -(16000 + int(pool_id[4:]))
    return int(pool_id) if pool_id.lstrip('-').isdigit() else None


def _team_name(team):
    return team.get('name') or f"{team.get('location', '')} {team.get('nickname', '')}".strip() or f"Team {team.get('id')}"


def _week_entry(player, season, week, source):
    for s in player.get('stats') or []:
        if (s.get('seasonId') == season and s.get('scoringPeriodId') == week
                and s.get('statSourceId') == source and s.get('statSplitTypeId', 1) == 1):
            return s
    return None


def _week_points(player, season, week, source):
    return (_week_entry(player, season, week, source) or {}).get('appliedTotal')


# (season, position, opponent pro-team id) -> (points to add to ESPN's
# projection, label) or None. Registered by app.py (matchup grades live
# there, built from the stats warehouse); None means no adjustment, so this
# module still works on its own.
_matchup_adjuster = None


def set_matchup_adjuster(fn):
    global _matchup_adjuster
    _matchup_adjuster = fn


def _matchup_adj(season, position, opp_id):
    if not _matchup_adjuster or opp_id is None:
        return None
    try:
        return _matchup_adjuster(season, position, opp_id)
    except Exception as e:      # a grading hiccup must never break the lineup
        print(f'[espn-fantasy] matchup adjust failed: {e}', flush=True)
        return None


# DraftKings vs ESPN on a team's score. ESPN's projected points allowed for a
# D/ST is ESPN's own view of the offense it faces, and the DraftKings implied
# total beats it (2026 wks 1-14, 352 games with a line: corr with points
# scored .45 vs .36). The gap carries into QB points (about 0.9 of the gap as
# a share of ESPN's team total) and D/ST points (about -0.16 per point); every
# season-split walk-forward improved both, and the QB effect is separate from
# F matchups. RB/WR/TE showed nothing that held out of sample. Shrunk ~20%
# (project_dst_matchup_backtest).
QB_MARKET_SHARE = 0.7
DST_MARKET_PTS = -0.13

# DraftKings player props vs ESPN's stat projection (nfl_props). The closing
# line beats ESPN on yardage and ties on catches; moving each projected stat
# this share of the way to the line improved projections in all 14 weeks of
# 2026 on top of the F-matchup and team-total adjustments (mean miss -0.09
# pts, most for RBs). Touchdowns stay ESPN's: there it's the better number.
# Points per stat are full PPR. Capped as a guard against a stale line; the
# 1st-99th percentile in the backtest was -1.9 to +1.0.
PROP_SHARE = {'pyd': 1.0, 'int': 1.0, 'ryd': 0.7, 'wyd': 0.4, 'rec': 0.5}
PROP_PTS = {'pyd': 0.04, 'int': -2.0, 'ryd': 0.1, 'wyd': 0.1, 'rec': 1.0}
PROP_ESPN_STAT = {'pyd': '3', 'int': '20', 'ryd': '24', 'wyd': '42', 'rec': '53'}
PROP_CAP = 3.0

# fn(season, week) -> {pro_team_id: DraftKings implied points}; registered by
# app.py, which holds the lines. None means no market adjustment.
_market_lines = None
_MARKET_TTL = 600
_market_cache = {}       # (season, week) -> (context, time); the same for every league


# fn(event ids) -> {ESPN athlete id: {stat: DraftKings line}}; registered by
# app.py (nfl_props). None means no prop adjustment.
_prop_lines = None


def set_market_lines(fn):
    global _market_lines
    _market_lines = fn
    _market_cache.clear()


def set_prop_lines(fn):
    global _prop_lines
    _prop_lines = fn
    _market_cache.clear()


def _market_context(league_id, season, week, cookies, schedule):
    """{'lines': {team: DraftKings points}, 'espn': {team: ESPN's projected
    points}, 'props': {player: {stat: DraftKings line}}} for `week`, or None.
    ESPN's number for an offense is the projected points allowed of the
    defense it faces. Cached 10 minutes."""
    if not _market_lines and not _prop_lines:
        return None
    hit = _market_cache.get((season, week))
    if hit and time.time() - hit[1] < _MARKET_TTL:
        return hit[0]
    ctx = _fetch_market(league_id, season, week, cookies, schedule)
    if ctx:
        _market_cache[(season, week)] = (ctx, time.time())
    return ctx


def _fetch_market(league_id, season, week, cookies, schedule):
    ctx = {'lines': {}, 'espn': {}, 'props': {}}
    if _prop_lines:
        try:
            ctx['props'] = _prop_lines({(t.get('games') or {}).get(week, {}).get('game_id')
                                        for t in schedule.values()} - {None}) or {}
        except Exception as e:      # context only; never break the lineup
            print(f'[espn-fantasy] prop lines failed: {e}', flush=True)
    try:
        lines = _market_lines(season, week) if _market_lines and league_id else None
        if lines:
            ids = {-16000 - t for t in schedule}
            espn = {}
            for e in fetch_players(league_id, season, [week], cookies, ids=ids, period=week):
                p = e.get('player') or {}
                proj = _week_entry(p, season, week, 1)
                game = schedule.get(p.get('proTeamId'), {}).get('games', {}).get(week)
                if proj and game and (proj.get('stats') or {}).get('120') is not None:
                    espn[game['opp']] = proj['stats']['120']
            ctx['lines'], ctx['espn'] = lines, espn
    except Exception as e:      # context only; never break the lineup
        print(f'[espn-fantasy] market lines failed: {e}', flush=True)
    return ctx if ctx['lines'] or ctx['props'] else None


def _market_adj(position, espn_proj, team_id, opp_id, market):
    """(points to add, DraftKings points, ESPN points) for a QB (his own
    offense) or D/ST (the offense it faces), or None."""
    if not market or not espn_proj or position not in ('QB', 'D/ST'):
        return None
    side = team_id if position == 'QB' else opp_id
    dk, es = (market.get('lines') or {}).get(side), (market.get('espn') or {}).get(side)
    if dk is None or es is None:
        return None
    gap = dk - es
    pts = QB_MARKET_SHARE * espn_proj * gap / max(es, 10.0) if position == 'QB' else DST_MARKET_PTS * gap
    return round(pts, 2), round(dk, 1), round(es, 1)


def _props_adj(player, season, week, market):
    """(points to add, [(stat, DraftKings line, ESPN's projected stat)]) for
    a player DraftKings has prop lines on, or None."""
    lines = ((market or {}).get('props') or {}).get(player.get('id'))
    stats = (_week_entry(player, season, week, 1) or {}).get('stats')
    if not lines or not stats:
        return None
    pts, detail = 0.0, []
    for k in PROP_SHARE:
        if k in lines:
            es = float(stats.get(PROP_ESPN_STAT[k]) or 0)
            pts += PROP_SHARE[k] * PROP_PTS[k] * (lines[k] - es)
            detail.append((k, lines[k], round(es, 1)))
    if not detail:
        return None
    return round(max(-PROP_CAP, min(PROP_CAP, pts)), 2), detail


def parse_roster(team, season, week, schedule, now_ms, market=None):
    players = []
    for e in (team.get('roster') or {}).get('entries', []):
        ppe = e.get('playerPoolEntry') or {}
        p = ppe.get('player') or {}
        pos = POSITIONS.get(p.get('defaultPositionId'))
        pro = schedule.get(p.get('proTeamId'), {})
        game = pro.get('games', {}).get(week)
        injury = (e.get('injuryStatus') or p.get('injuryStatus') or 'ACTIVE').upper()
        bye = game is None
        proj = _week_points(p, season, week, 1)
        actual = _week_points(p, season, week, 0)
        kickoff = game.get('kickoff_ms') if game else None
        locked = bool(ppe.get('lineupLocked')) or bool(kickoff and kickoff <= now_ms)
        out = injury in OUT_STATUSES or bye
        prp = None if out or not proj else _props_adj(p, season, week, market)
        players.append({
            'id': p.get('id'), 'name': p.get('fullName', '?'), 'position': pos,
            'pro_team_id': p.get('proTeamId'), 'team': pro.get('abbrev'),
            'slot': e.get('lineupSlotId'),
            'eligible': [s for s in p.get('eligibleSlots', []) if s not in BENCH_SLOTS],
            'injury': injury, 'injury_label': INJURY_LABELS.get(injury),
            'bye': bye, 'out': out, 'locked': locked,
            'proj': round(proj, 1) if proj is not None else None,
            'eff_proj': 0.0 if out else (proj or 0.0),
            'actual': round(actual, 1) if actual is not None else None,
            'opp_id': game.get('opp') if game else None,
            'opp': schedule.get(game.get('opp'), {}).get('abbrev') if game else None,
            'home': game.get('home') if game else None,
            'game_id': game.get('game_id') if game else None,
            'kickoff_ms': kickoff,
            'owned': (p.get('ownership') or {}).get('percentOwned'),
            'owned_change': (p.get('ownership') or {}).get('percentChange'),
            'props_adj': prp[0] if prp else 0.0, 'props': prp[1] if prp else None,
        })
    for p in players:
        adj = None if p['out'] or not p['eff_proj'] else _matchup_adj(season, p['position'], p['opp_id'])
        mkt = None if p['out'] else _market_adj(p['position'], p['eff_proj'], p['pro_team_id'], p['opp_id'], market)
        p['espn_proj'] = p['proj']
        p['matchup_adj'] = adj[0] if adj else 0.0
        p['market_adj'], p['market'] = (mkt[0], mkt[1:]) if mkt else (0.0, None)
        if adj or mkt or p['props_adj']:
            p['eff_proj'] = max(0.0, p['eff_proj'] + (adj[0] if adj else 0.0) + (mkt[0] if mkt else 0.0)
                                + p['props_adj'])
            p['proj'] = round(p['eff_proj'], 1)
    for p in players:
        # Likely range, 10th-90th percentile of the same normal beat_prob uses.
        spread = 1.2816 * sd(p) if not p['out'] else 0.0
        p['lo'], p['hi'] = round(max(0.0, p['eff_proj'] - spread), 1), round(p['eff_proj'] + spread, 1)
    return players


def sd(player):
    a, b = SD_FIT.get(player.get('position'), (3.5, 0.3))
    return a + b * max(player['eff_proj'], 0.0)


def beat_prob(a, b):
    """P(a outscores b) this week from ESPN projections and SD_FIT. A player
    who can't play is a certain loss."""
    if a['out'] and b['out']:
        return 0.5
    if a['out']:
        return 0.0
    if b['out']:
        return 1.0
    z = (a['eff_proj'] - b['eff_proj']) / math.sqrt(sd(a) ** 2 + sd(b) ** 2)
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def optimize(players, slot_counts):
    """{player_id: slot_id} for the starters of the highest-projected legal
    lineup. Locked players (game started) stay where they are; ties keep the
    current lineup. Exact (small assignment LP) so combo slots like OP or
    RB/WR are handled, not just FLEX."""
    import pulp

    slots = [s for s in STARTER_SLOT_ORDER if slot_counts.get(s)]
    prob = pulp.LpProblem('lineup', pulp.LpMaximize)
    x = {}
    for p in players:
        for s in slots:
            if s in p['eligible']:
                x[p['id'], s] = pulp.LpVariable(f"x_{p['id']}_{s}".replace('-', 'm'), cat='Binary')
    by_id = {p['id']: p for p in players}
    prob += pulp.lpSum(v * (by_id[pid]['eff_proj'] + (0.01 if by_id[pid]['slot'] == s else 0))
                       for (pid, s), v in x.items())
    for s in slots:
        prob += pulp.lpSum(v for (pid, ss), v in x.items() if ss == s) <= slot_counts[s]
    for p in players:
        mine = [v for (pid, s), v in x.items() if pid == p['id']]
        if p['locked']:
            for (pid, s), v in x.items():
                if pid == p['id']:
                    prob += v == (1 if s == p['slot'] else 0)
        elif mine:
            prob += pulp.lpSum(mine) <= 1
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return {pid: s for (pid, s), v in x.items() if (v.value() or 0) > 0.5}


def _sum_sd(players):
    return math.sqrt(sum(sd(p) ** 2 for p in players)) if players else 0.0


def win_prob(mine, theirs):
    """P(my starters outscore theirs), independent normals. None without an opponent."""
    if theirs is None:
        return None
    diff = sum(p['eff_proj'] for p in mine) - sum(p['eff_proj'] for p in theirs)
    spread = math.sqrt(_sum_sd(mine) ** 2 + _sum_sd(theirs) ** 2) or 1.0
    return 0.5 * (1 + math.erf(diff / spread / math.sqrt(2)))


def build_decisions(players, slot_counts):
    """Lineup rows in slot order, each with the start/sit verdict and the
    closest bench alternative, plus the swaps that turn the current lineup
    into the best one."""
    best = optimize(players, slot_counts)
    by_id = {p['id']: p for p in players}
    starters_now = [p for p in players if p['slot'] not in BENCH_SLOTS]
    starters_best = [by_id[pid] for pid in best]
    bench_best = [p for p in players if p['id'] not in best]

    rows = []
    for s in STARTER_SLOT_ORDER:
        for pid in sorted([pid for pid, ss in best.items() if ss == s], key=lambda i: -by_id[i]['eff_proj']):
            p = by_id[pid]
            alts = [b for b in bench_best if s in b['eligible'] and not b['locked'] and not b['out']]
            alt = max(alts, key=lambda b: b['eff_proj'], default=None)
            conf = beat_prob(p, alt) if alt else None
            rows.append({'slot': s, 'slot_label': SLOT_LABELS[s], 'player': p, 'alt': alt, 'conf': conf,
                         'coin_flip': conf is not None and conf < COIN_FLIP,
                         'moved_in': p['slot'] in BENCH_SLOTS})
    for s in STARTER_SLOT_ORDER:
        missing = slot_counts.get(s, 0) - sum(1 for ss in best.values() if ss == s)
        rows.extend({'slot': s, 'slot_label': SLOT_LABELS[s], 'player': None} for _ in range(max(0, missing)))

    going_in = sorted([p for p in starters_best if p['slot'] in BENCH_SLOTS], key=lambda p: -p['eff_proj'])
    going_out = sorted([p for p in starters_now if p['id'] not in best], key=lambda p: p['eff_proj'])
    swaps = []
    for p_in in going_in:
        # Pair with the benched starter who shares a position when possible.
        match = next((o for o in going_out if o['position'] == p_in['position']), going_out[0] if going_out else None)
        if match:
            going_out.remove(match)
        swaps.append({'in': p_in, 'out': match, 'conf': beat_prob(p_in, match) if match else None,
                      'gain': round(p_in['eff_proj'] - (match['eff_proj'] if match else 0), 1)})
    # Starters to bench with no one better to bring in (e.g. out, nobody eligible).
    for o in going_out:
        swaps.append({'in': None, 'out': o, 'conf': None, 'gain': round(-o['eff_proj'], 1)})

    bench = sorted(bench_best, key=lambda p: (p['position'] or '', -p['eff_proj']))
    return {'rows': rows, 'swaps': swaps, 'bench': bench,
            'proj_now': round(sum(p['eff_proj'] for p in starters_now), 1),
            'proj_best': round(sum(p['eff_proj'] for p in starters_best), 1),
            'starters_now': starters_now, 'starters_best': starters_best}


def _cover(p, slot_of, starters, bench, news_ms):
    """(backup, slider) if `p` sits: the best bench player whose game hasn't
    started when p's news lands, taking p's slot directly (slider None) or
    the slot of a starter who slides into p's (both still unlocked then).
    None when nobody can."""
    late = lambda x: x['kickoff_ms'] and x['kickoff_ms'] > news_ms and not x['locked']
    hole = slot_of[p['id']]
    best = None
    for b in bench:
        if not late(b):
            continue
        ways = [None] if hole in b['eligible'] else []
        ways += [q for q in starters if q is not p and late(q) and hole in q['eligible']
                 and slot_of[q['id']] in b['eligible']]
        if ways and (best is None or b['eff_proj'] > best[0]['eff_proj']):
            best = (b, ways[0])
    return best


def game_time_calls(players, now_ms, lineup=None):
    """Starters listed questionable or doubtful whose status isn't settled
    yet (it lands with the inactives, 90 minutes before their kickoff).
    For each: who on the bench could still replace them at that point,
    whether swapping slots with another starter now keeps a better
    replacement open (a late-game WR in FLEX can be covered by a late RB),
    their expected points from PLAY_RATE, and a bench player worth more
    than that to start now instead. `lineup` = {player id: slot} to judge
    (the recommended lineup, so a backup named here isn't one the moves
    already start); default the current one. Slots in each call are that
    lineup's."""
    slot_of = lineup if lineup is not None else {p['id']: p['slot'] for p in players if p['slot'] not in BENCH_SLOTS}
    starters = [p for p in players if p['id'] in slot_of]
    bench = [b for b in players if b['id'] not in slot_of and b['slot'] != 21 and not b['out']]
    calls = []
    for p in starters:
        rate = PLAY_RATE.get(p['injury'])
        if rate is None or p['locked'] or not p['kickoff_ms']:
            continue
        news_ms = p['kickoff_ms'] - INACTIVES_LEAD_MS
        if news_ms <= now_ms:
            continue
        cover = _cover(p, slot_of, starters, bench, news_ms)
        move = None
        for x in starters:
            if (x is p or x['locked'] or x['out'] or slot_of[x['id']] == slot_of[p['id']]
                    or slot_of[p['id']] not in x['eligible'] or slot_of[x['id']] not in p['eligible']):
                continue
            c = _cover(p, {**slot_of, p['id']: slot_of[x['id']], x['id']: slot_of[p['id']]}, starters, bench, news_ms)
            # Worth a slot shuffle only for a clearly better fallback.
            if c and c[0]['eff_proj'] >= (cover[0]['eff_proj'] if cover else 0.0) + 1.0 \
                    and (move is None or c[0]['eff_proj'] > move[1][0]['eff_proj']):
                move = (x, c)
        fallback = move[1] if move else cover
        ev = rate * p['eff_proj'] + (1 - rate) * (fallback[0]['eff_proj'] if fallback else 0.0)
        alts = [b for b in bench if slot_of[p['id']] in b['eligible'] and not b['locked']]
        alt = max(alts, key=lambda b: b['eff_proj'], default=None)
        via = cover[1] if cover else None
        calls.append({
            'player': p, 'slot': slot_of[p['id']], 'rate': rate, 'news_ms': news_ms,
            'cover': cover[0] if cover else None, 'via': via, 'via_slot': slot_of[via['id']] if via else None,
            'move': move[0] if move else None, 'move_slot': slot_of[move[0]['id']] if move else None,
            'move_cover': move[1][0] if move else None,
            'move_by_ms': min(p['kickoff_ms'], move[0]['kickoff_ms']) if move else None,
            'ev': round(ev, 1),
            'safer': alt if alt and alt['eff_proj'] > ev else None,
        })
    return calls


def _weekly(player, season, weeks, schedule):
    """{week: ESPN projection} for a player JSON, 0 on a bye week."""
    games = schedule.get(player.get('proTeamId'), {}).get('games', {})
    return {w: (0.0 if w not in games else (_week_points(player, season, w, 1) or 0.0)) for w in weeks}


def _opp_label(schedule, pro_team_id, week):
    """'vs CHI' / 'at CHI' for a team's game that week, None on a bye."""
    g = schedule.get(pro_team_id, {}).get('games', {}).get(week)
    if not g:
        return None
    return ('vs ' if g.get('home') else 'at ') + (schedule.get(g.get('opp'), {}).get('abbrev') or '?')


def _box(stats, pos):
    """The handful of ESPN stat ids a game breakdown needs."""
    g = lambda k: float((stats or {}).get(k) or 0)
    return {'tgt': g('58'), 'car': g('23'), 'rec': g('53'), 'att': g('0') if pos == 'QB' else 0.0,
            'yds': g('42') + g('24') + (g('3') if pos == 'QB' else 0.0),
            'td': g('43') + g('25') + (g('4') if pos == 'QB' else 0.0),
            'int': g('20') if pos == 'QB' else 0.0, 'fum': g('72'),
            # points before touchdowns and turnovers, full PPR
            'base': g('53') + 0.1 * (g('42') + g('24')) + 0.04 * g('3')}


def _pa_points(pa):
    """ESPN's default D/ST points-allowed tiers."""
    for cap, pts in ((0, 5), (6, 4), (13, 3), (17, 1), (27, 0), (34, -1), (45, -3)):
        if pa <= cap:
            return pts
    return -5


def _ya_points(ya):
    """ESPN's default D/ST yards-allowed tiers."""
    for cap, pts in ((99, 5), (199, 3), (299, 2), (349, 0), (399, -1), (449, -3), (499, -5), (549, -6)):
        if ya <= cap:
            return pts
    return -7


# fn(game_id, pro_team_id) -> {'fg': [(yards, made)], 'rz', 'td'} for that
# team's offense in a finished game, from play-by-play. Registered by app.py
# (the stats warehouse lives there); without it kicker lines use ESPN's
# box score alone.
_kicking_context = None


def set_kicking_context(fn):
    global _kicking_context
    _kicking_context = fn


def _count(v, one, many):
    return f"{v:.0f} {one if round(v) == 1 else many}"


def _join(words):
    return words[0] if len(words) == 1 else ', '.join(words[:-1]) + ' and ' + words[-1]


def miss_breakdown(pos, proj_stats, act_stats, proj_pts, act_pts, kicks=None, team=None):
    """Why one game landed where it did against ESPN's projection, from
    ESPN's own stat-level projection. Skill players: volume (targets,
    carries, passes), what he did with them, touchdowns and turnovers (TDs
    ~42% of misses, volume ~32%, efficiency ~24% in 2026,
    project_espn_miss_decomposition). Kickers: kicks vs expected, makes and
    misses (distances from `kicks`, see set_kicking_context) and how often
    `team` reached the red zone. D/ST: points and yards allowed, sacks and
    takeaways, return TDs. None of it carries over to the next week, so
    this is a story, not a signal. Returns {'parts': [[key, text], ...],
    'driver'} (driver: the key that moved the score most, None within 3
    points; a 'ctx' part is a separate sentence), or None."""
    if not proj_stats or not act_stats:
        return None
    n, miss = _count, act_pts - proj_pts
    if pos == 'K':
        g = lambda st, k: float(st.get(k) or 0)
        fga, xpa, xpm = g(act_stats, '84'), g(act_stats, '87'), g(act_stats, '86')
        pfga, pxpa = g(proj_stats, '84'), g(proj_stats, '87')
        parts = [['vol', f"{n(fga, 'field goal try', 'field goal tries')} and {n(xpa, 'extra point', 'extra points')} "
                         f"(ESPN expected {pfga:.0f} and {pxpa:.0f})"]]
        got = []
        if kicks and kicks['fg'] and len(kicks['fg']) == round(fga):   # ESPN's play-by-play misses the odd kick
            made = [f"{d}" for d, ok in kicks['fg'] if ok]
            missed = [f"{d}" for d, ok in kicks['fg'] if not ok]
            if made:
                got.append('made from ' + _join(made))
            if missed:
                got.append('missed from ' + _join(missed))
        elif fga:
            got.append(f"made {g(act_stats, '83'):.0f} of {fga:.0f}")
        if xpa > xpm:
            got.append('missed ' + ('an extra point' if xpa - xpm == 1 else f'{xpa - xpm:.0f} extra points'))
        if got:
            parts.append(['got', ', '.join(got)])
        if kicks and team:
            times = {0: 'never reached the red zone', 1: 'reached the red zone once', 2: 'reached the red zone twice'}
            parts.append(['ctx', f"{team} scored {'no TDs' if not kicks['td'] else n(kicks['td'], 'TD', 'TDs')} and "
                                  + times.get(kicks['rz'], f"reached the red zone {kicks['rz']} times")])
        tries, ptries = fga + xpa, pfga + pxpa
        v = (tries - ptries) * proj_pts / ptries if ptries else 0.0
        pieces = {'vol': v, 'got': miss - v}
    elif pos == 'D/ST':
        g = lambda st, k: float(st.get(k) or 0)
        a = {k: g(act_stats, k) for k in ('120', '127', '99', '95', '96', '98', '97', '105')}
        p = {k: g(proj_stats, k) for k in a}
        parts = [['pa', f"Allowed {a['120']:.0f} points and {a['127']:.0f} yards "
                        f"(ESPN expected {p['120']:.0f} and {p['127']:.0f})"]]
        plays = [n(a[k], one, many) for k, one, many in (
            ('99', 'sack', 'sacks'), ('95', 'INT', 'INTs'), ('96', 'fumble recovery', 'fumble recoveries'),
            ('98', 'safety', 'safeties'), ('97', 'blocked kick', 'blocked kicks')) if a[k]]
        parts.append(['plays', ', '.join(plays) if plays else 'no sacks or takeaways'])
        if a['105']:
            parts.append(['td', n(a['105'], 'TD', 'TDs')])
        takeaways = lambda x: x['99'] + 2 * (x['95'] + x['96'] + x['98'] + x['97'])
        pieces = {'pa': _pa_points(a['120']) - _pa_points(p['120']) + _ya_points(a['127']) - _ya_points(p['127']),
                  'plays': takeaways(a) - takeaways(p), 'td': 6 * (a['105'] - p['105'])}
    elif pos in ('QB', 'RB', 'WR', 'TE'):
        p, a = _box(proj_stats, pos), _box(act_stats, pos)
        if pos == 'QB':
            vol = f"{n(a['att'], 'pass', 'passes')}, {n(a['car'], 'run', 'runs')} (ESPN expected {p['att']:.0f} and {p['car']:.0f})"
            opp = lambda b: b['att'] + b['car']
        elif pos == 'RB':
            vol = f"{n(a['car'], 'carry', 'carries')}, {n(a['tgt'], 'target', 'targets')} (ESPN expected {p['car']:.0f} and {p['tgt']:.0f})"
            opp = lambda b: b['car'] + b['tgt']
        else:
            vol = f"{n(a['tgt'], 'target', 'targets')} (ESPN expected {p['tgt']:.0f})"
            opp = lambda b: b['tgt']
        got = (f"{n(a['rec'], 'catch', 'catches')}, " if pos in ('WR', 'TE') else '') + f"{a['yds']:.0f} yards"
        to = ', '.join(([n(a['int'], 'INT', 'INTs')] if a['int'] else []) +
                       ([n(a['fum'], 'fumble lost', 'fumbles lost')] if a['fum'] else []))
        parts = [['vol', vol], ['got', got], ['td', 'no TD' if not a['td'] else n(a['td'], 'TD', 'TDs')]]
        if to:
            parts.append(['to', to])
        v = (opp(a) - opp(p)) * p['base'] / opp(p) if opp(p) > 0 else 0.0
        pieces = {'vol': v, 'got': a['base'] - p['base'] - v, 'td': (a['td'] - p['td']) * (4 if pos == 'QB' else 6),
                  'to': -2 * (a['int'] + a['fum'] - p['int'] - p['fum']) if to else 0.0}
    else:
        return None
    driver = None
    if abs(miss) >= 3:
        shown = {k for k, _ in parts}
        same = {k: x for k, x in pieces.items() if k in shown and x * miss > 0}
        driver = max(same, key=lambda k: abs(same[k])) if same else None
    return {'parts': parts, 'driver': driver}


def _history(player, season, week, schedule, n=6):
    """The player's last `n` games before `week`: [{week, opp, actual, proj,
    why}] (bye weeks skipped; actual None if ESPN has no line, i.e. didn't
    play; why from miss_breakdown)."""
    games = schedule.get(player.get('proTeamId'), {}).get('games', {})
    pos = POSITIONS.get(player.get('defaultPositionId'))
    out = []
    for w in range(week - 1, 0, -1):
        if w not in games:
            continue
        ae, pe = _week_entry(player, season, w, 0), _week_entry(player, season, w, 1)
        a, pr = (ae or {}).get('appliedTotal'), (pe or {}).get('appliedTotal')
        why = None
        if ae and pe and a is not None:
            kicks = None
            if pos == 'K' and _kicking_context:
                try:
                    kicks = _kicking_context(games[w].get('game_id'), player.get('proTeamId'))
                except Exception as e:      # context only; never break the page
                    print(f'[espn-fantasy] kicking context failed: {e}', flush=True)
            why = miss_breakdown(pos, pe.get('stats'), ae.get('stats'), pr or 0.0, a, kicks,
                                 schedule.get(player.get('proTeamId'), {}).get('abbrev'))
        out.append({'week': w, 'opp': _opp_label(schedule, player.get('proTeamId'), w),
                    'actual': round(a, 1) if a is not None else None,
                    'proj': round(pr, 1) if pr is not None else None, 'why': why})
        if len(out) == n:
            break
    return out[::-1]


def best_lineup(cands, slot_counts):
    """(total, chosen) for the best lineup from cands = [(player, pts)], each
    player dict carrying 'eligible'. Fills single-position slots first, then
    combo slots (RB/WR, WR/TE, FLEX, OP) from what's left: exact when combo
    slots are supersets of the single ones, as in standard ESPN leagues.
    Fast enough to call thousands of times when scoring pickups."""
    order = [s for s in (0, 2, 4, 6, 16, 17, 3, 5, 23, 7) if slot_counts.get(s)]
    pool = sorted(cands, key=lambda c: -c[1])
    used, chosen, total = set(), [], 0.0
    for s in order:
        for _ in range(slot_counts[s]):
            pick = next((c for c in pool if id(c[0]) not in used and s in c[0]['eligible']), None)
            if pick is None:
                break
            used.add(id(pick[0]))
            chosen.append(pick)
            total += pick[1]
    return total, chosen


def _fa_view(e, season, week, weeks, schedule, now_ms, market=None):
    p = e.get('player') or {}
    pro = schedule.get(p.get('proTeamId'), {})
    game = pro.get('games', {}).get(week)
    injury = (p.get('injuryStatus') or 'ACTIVE').upper()
    weekly = _weekly(p, season, weeks, schedule)
    out = injury in OUT_STATUSES or game is None
    if out:
        weekly[week] = 0.0
    kickoff = game.get('kickoff_ms') if game else None
    if kickoff and kickoff <= now_ms:
        weekly[week] = 0.0          # this week's game already started: no help now
    espn_proj = weekly[week]
    pos = POSITIONS.get(p.get('defaultPositionId'))
    adj = _matchup_adj(season, pos, game.get('opp')) if weekly[week] and game else None
    mkt = _market_adj(pos, espn_proj, p.get('proTeamId'), game.get('opp'), market) if game else None
    prp = _props_adj(p, season, week, market) if weekly[week] and game else None
    if adj or mkt or prp:
        weekly[week] = max(0.0, weekly[week] + (adj[0] if adj else 0.0) + (mkt[0] if mkt else 0.0)
                           + (prp[0] if prp else 0.0))
    own = p.get('ownership') or {}
    wpd = e.get('waiverProcessDate')
    history = _history(p, season, week, schedule)
    return {
        'id': p.get('id'), 'name': p.get('fullName', '?'), 'position': POSITIONS.get(p.get('defaultPositionId')),
        'team': pro.get('abbrev'), 'pro_team_id': p.get('proTeamId'),
        'eligible': [s for s in p.get('eligibleSlots', []) if s not in BENCH_SLOTS],
        'injury': injury, 'injury_label': INJURY_LABELS.get(injury), 'bye': game is None, 'out': out,
        'opp': schedule.get(game.get('opp'), {}).get('abbrev') if game else None, 'opp_id': game.get('opp') if game else None,
        'home': game.get('home') if game else None, 'kickoff_ms': kickoff,
        'weekly': weekly, 'proj': round(weekly[week], 1), 'eff_proj': weekly[week],
        'espn_proj': round(espn_proj, 1), 'matchup_adj': adj[0] if adj else 0.0,
        'market_adj': mkt[0] if mkt else 0.0, 'market': mkt[1:] if mkt else None,
        'props_adj': prp[0] if prp else 0.0, 'props': prp[1] if prp else None,
        'status': (e.get('status') or 'FREEAGENT').upper(),
        'waiver_ms': wpd if (e.get('status') or '').upper() == 'WAIVERS' else None,
        'owned': own.get('percentOwned'), 'owned_change': own.get('percentChange'),
        'history': history, 'opps': {w: _opp_label(schedule, p.get('proTeamId'), w) for w in weeks},
    }


def score_pickups(players, free_agents, slot_counts, weeks, matchup_weeks, limit=4):
    """A sequence of add/drop moves, best first: each step tries every free
    agent against every droppable player, keeps the swap that adds the most
    projected points to your best lineup over this matchup's weeks (ties
    broken by the rest of the season), applies it, and repeats. So every
    move has its own drop, and each gain is on top of the moves before it.
    Only real gains are returned."""
    mset = set(matchup_weeks)

    def totals(roster):
        """(matchup total, rest-of-season total): one lineup per week, shared."""
        per = {w: best_lineup([(p, p['weekly'][w]) for p in roster], slot_counts)[0] for w in weeks}
        return sum(v for w, v in per.items() if w in mset), sum(per.values())

    roster = list(players)
    # The 8 best free agents at each position, so a TE, K or D/ST upgrade is
    # never crowded out by a deep pool of RBs and WRs.
    pool, per_pos = [], {}
    for f in sorted([f for f in free_agents if sum(f['weekly'].values()) > 0],
                    key=lambda f: -sum(f['weekly'][w] for w in matchup_weeks)):
        if per_pos.setdefault(f['position'], 0) < 8:
            per_pos[f['position']] += 1
            pool.append(f)
    moves = []
    while len(moves) < limit and pool:
        base_m, base_r = totals(roster)
        # The best drop for any add is almost always one of the players whose
        # removal costs least on its own, so only those are tried.
        droppable = [p for p in roster if p.get('slot') != 21 and not p.get('locked')]
        cost = {id(d): tuple(b - t for b, t in zip((base_m, base_r), totals([p for p in roster if p is not d])))
                for d in droppable}
        ranked = sorted(droppable, key=lambda d: (cost[id(d)], sum(d['weekly'].values())))
        cheap = ranked[:5]
        best = None
        for f in pool:
            # Plus anyone at the same position: a starter is costly to drop on
            # their own but free to swap for a better player at their spot.
            for d in cheap + [d for d in ranked[5:] if d['position'] == f['position']]:
                gm, gr = (t - b for t, b in zip(totals([p for p in roster if p is not d] + [f]), (base_m, base_r)))
                # Ties (several bench players cost nothing to drop) go to the
                # one worth least over the rest of the season.
                rank = (round(gm, 2), round(gr, 2), -sum(d['weekly'].values()))
                if best is None or rank > best[4]:
                    best = (f, d, gm, gr, rank)
        if not best or (best[2] < 0.5 and best[3] < 1.0):
            break
        f, d, gm, gr, _ = best
        moves.append({'player': f, 'drop': d, 'gain_matchup': round(gm, 1), 'gain_ros': round(gr, 1)})
        roster = [p for p in roster if p is not d] + [f]
        pool.remove(f)
    return moves


def best_available(free_agents, matchup_weeks, per_pos=3):
    by = {}
    for f in free_agents:
        f['matchup_proj'] = round(sum(f['weekly'][w] for w in matchup_weeks), 1)
    for f in sorted(free_agents, key=lambda f: -f['matchup_proj']):
        lst = by.setdefault(f['position'], [])
        if len(lst) < per_pos and not f['out']:
            lst.append(f)
    return [(pos, by[pos]) for pos in ('QB', 'RB', 'WR', 'TE', 'D/ST', 'K') if by.get(pos)]


def _matchup(raw, team_id, week):
    """(opponent team id, matchup weeks, {team_id: {week: points}}) for the
    matchup period containing `week`; playoff periods can span two weeks."""
    periods = ((raw.get('settings') or {}).get('scheduleSettings') or {}).get('matchupPeriods') or {}
    mp, weeks = next(((int(k), sorted(w)) for k, w in periods.items() if week in w), (week, [week]))
    for m in raw.get('schedule') or []:
        if m.get('matchupPeriodId') != mp:
            continue
        home, away = m.get('home') or {}, m.get('away') or {}
        if team_id in (home.get('teamId'), away.get('teamId')):
            pts = {side.get('teamId'): {int(k): v for k, v in (side.get('pointsByScoringPeriod') or {}).items()}
                   for side in (home, away)}
            opp = away.get('teamId') if home.get('teamId') == team_id else home.get('teamId')
            return opp, weeks, pts
    return None, weeks, {}


_VIEW_CACHE = {}
_VIEW_TTL = 120   # the pickup search is the slow part; ESPN data is cached 5 min anyway


def load_league(league_id, season, week, cfg, schedule, now_ms=None, pickups=True):
    """One view per team in this league owned by any configured login.
    pickups=False skips the free-agent read and pickup search (the alert job
    only needs lineups). Full results are reused for _VIEW_TTL seconds."""
    key = (league_id, season, week, pickups)
    states = game_states(season, week) if now_ms is None else {}
    # Fresh reads while games are on, and in the run-up to a kickoff, when
    # inactives land and a starter can be ruled out.
    live = any(st['state'] == 'in' for st in states.values()) or (now_ms is None and _kickoff_soon(schedule, week))
    hit = _VIEW_CACHE.get(key) if now_ms is None else None
    if hit and time.time() - hit[0] < (40 if live else _VIEW_TTL):
        return hit[1]
    views = _load_league(league_id, season, week, cfg, schedule, now_ms, pickups, states, live)
    if now_ms is None:
        _VIEW_CACHE[key] = (time.time(), views)
    return views


def _kickoff_soon(schedule, week, now_ms=None):
    now_ms = now_ms or int(time.time() * 1000)
    return any(now_ms < g['kickoff_ms'] <= now_ms + INACTIVES_LEAD_MS + 15 * 60 * 1000
               for t in schedule.values() for w, g in t.get('games', {}).items()
               if w == week and g.get('kickoff_ms'))


def free_agent_for(league_id, season, week, slot, now_ms=None):
    """The best free agent (not on waivers, so addable now) who can fill
    `slot` this week and whose game hasn't started, or None. For alerts when
    nobody on the bench can replace a starter who's out."""
    cfg = config()
    schedule = pro_schedule(season)
    now_ms = now_ms or int(time.time() * 1000)
    try:
        raw = fetch_players(league_id, season, [week], cfg['cookies_for'].get(league_id), free_agents=True, period=week)
    except LeagueError:
        return None
    market = _market_context(league_id, season, week, cfg['cookies_for'].get(league_id), schedule)
    fas = [_fa_view(e, season, week, [week], schedule, now_ms, market) for e in raw]
    ok = [f for f in fas if slot in f['eligible'] and f['status'] == 'FREEAGENT' and f['eff_proj'] > 0]
    return max(ok, key=lambda f: f['eff_proj'], default=None)


def _load_league(league_id, season, week, cfg, schedule, now_ms, pickups, states=None, live=False):
    now_ms = now_ms if now_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    raw = fetch_league(league_id, season, week, cfg['cookies_for'].get(league_id),
                       ttl=_TTL['live'] if live else None)
    settings = raw.get('settings') or {}
    slot_counts = {int(k): v for k, v in ((settings.get('rosterSettings') or {}).get('lineupSlotCounts') or {}).items()
                   if v and int(k) not in BENCH_SLOTS}
    teams = raw.get('teams') or []
    mine = [t for t in teams if cfg['swids'] & {o.upper() for o in t.get('owners') or []}]
    if not mine:
        raise LeagueError("Couldn't find your team in this league. ESPN_SWID (or ESPN_SWID_2, ...) must be "
                          "the SWID cookie of an account that owns a team in it.")
    final = ((raw.get('status') or {}).get('finalScoringPeriod')) or 17
    weeks = list(range(week, max(week, final) + 1))
    # Future-week projections for my teams and this week's opponents, plus the
    # free-agent pool, each in one request for the whole league.
    ids = set()
    for t in mine:
        opp_id = _matchup(raw, t['id'], week)[0]
        for team in [t] + [x for x in teams if x['id'] == opp_id]:
            ids |= {(e.get('playerPoolEntry') or {}).get('player', {}).get('id') for e in (team.get('roster') or {}).get('entries', [])}
    cookies = cfg['cookies_for'].get(league_id)
    season_weeks = list(range(1, max(week, final) + 1))
    market = _market_context(league_id, season, week, cookies, schedule)
    try:
        future = {e['player']['id']: e['player']
                  for e in fetch_players(league_id, season, season_weeks, cookies, ids=ids - {None}, period=week)}
        fas = [_fa_view(e, season, week, weeks, schedule, now_ms, market)
               for e in fetch_players(league_id, season, season_weeks, cookies, free_agents=True, period=week)] if pickups else []
    except LeagueError:
        future, fas = {}, []
    fas = [f for f in fas if f['eligible'] and f['position']]
    return [_team_view(raw, settings, slot_counts, teams, t, league_id, season, week, schedule, now_ms,
                       weeks, future, fas, states or {}, market) for t in mine]


def _attach_weekly(players, season, week, weeks, schedule, future):
    """Every player's {week: projection}: this week from the roster read
    (injury and bye already applied), later weeks from the future read."""
    for p in players:
        f = future.get(p['id'])
        p['weekly'] = _weekly(f, season, weeks, schedule) if f else {w: 0.0 for w in weeks}
        p['history'] = _history(f, season, week, schedule) if f else []
        p['opps'] = {w: _opp_label(schedule, p['pro_team_id'], w) for w in weeks}
        if p['injury'] in ('INJURY_RESERVE', 'SUSPENSION'):
            p['weekly'] = {w: 0.0 for w in weeks}
        p['weekly'][week] = p['eff_proj']


def _matchup_total(players, current_lineup, week, matchup_weeks, slot_counts, played):
    """(projected points, sd) for the whole matchup: weeks already played
    count their real points; this week uses `current_lineup` with live points
    (actual so far + pro-rated projection); later weeks assume the best
    lineup."""
    pts, var = 0.0, 0.0
    for w in matchup_weeks:
        if w < week:
            pts += played.get(w, 0.0)
            continue
        if w == week:
            for p in current_lineup:
                pts += p.get('live_pts', p['eff_proj'])
                var += (sd(p) * p.get('live_sd_factor', 1.0)) ** 2
            continue
        for p, v in best_lineup([(p, p['weekly'][w]) for p in players], slot_counts)[1]:
            pts += v
            var += sd({'position': p['position'], 'eff_proj': v, 'out': v == 0}) ** 2
    return pts, math.sqrt(var)


SWING_Z = 1.2816   # boom / bust = a player's 90th / 10th percentile, the same range as lo / hi


def _cdf(d, s):
    return 0.5 * (1 + math.erf(d / (s or 1.0) / math.sqrt(2)))


def _left(group):
    """(players still to play, their projected points still to come)."""
    left = [p for p in group if not p['out'] and p.get('game_state', 'pre') != 'post']
    so_far = lambda p: (p.get('actual') or 0.0) if p.get('game_state') == 'in' else 0.0
    return len(left), round(sum(p.get('live_pts', p['eff_proj']) - so_far(p) for p in left), 1)


def scout(decisions, opp_players, opp_starters, slot_counts, opp_total, my_pts, my_sd, o_pts, o_sd):
    """Your recommended lineup against the opponent's actual one.
      battles  slot by slot, both players (live points once games start)
      holes    their starters who are out or on bye, each with the bench
               player their best lineup would bring in (or None)
      win_if_fixed  your chance if they make those swaps (you're shown the
               chance against the lineup they've actually set)
      swing    the three starters, either side, whose game moves your
               chance most: chance if they hit their 90th percentile vs
               their 10th, everything else as projected
      left_mine / left_theirs  (players still to play, points still to come)
    `opp_total(lineup)` -> (points, sd) of their matchup with that lineup."""
    mine_by, theirs_by = {}, {}
    for r in decisions['rows']:
        if r['player']:
            mine_by.setdefault(r['slot'], []).append(r['player'])
    for p in opp_starters:
        theirs_by.setdefault(p['slot'], []).append(p)
    battles = []
    for s in STARTER_SLOT_ORDER:
        a = mine_by.get(s, [])
        b = sorted(theirs_by.get(s, []), key=lambda p: -p.get('live_pts', p['eff_proj']))
        for i in range(max(len(a), len(b), slot_counts.get(s, 0))):
            battles.append({'slot': s, 'label': SLOT_LABELS[s],
                            'mine': a[i] if i < len(a) else None, 'theirs': b[i] if i < len(b) else None})

    holes = [{'out': s['out'], 'in': s['in']}
             for s in build_decisions(opp_players, slot_counts)['swaps']
             if s['out'] and s['out']['out'] and not s['out']['locked']]
    win_if_fixed = None
    fixes = [h for h in holes if h['in']]
    if fixes:
        gone = {id(h['out']) for h in fixes}
        f_pts, f_sd = opp_total([p for p in opp_starters if id(p) not in gone] + [h['in'] for h in fixes])
        win_if_fixed = _cdf(my_pts - f_pts, math.hypot(my_sd, f_sd))

    d, spread = my_pts - o_pts, math.hypot(my_sd, o_sd)
    swing = []
    for side, group in (('mine', decisions['starters_best']), ('theirs', opp_starters)):
        sign = 1 if side == 'mine' else -1
        for p in group:
            sdp = 0.0 if p['out'] else sd(p) * p.get('live_sd_factor', 1.0)
            if sdp < 0.5:
                continue
            rest = math.sqrt(max(spread ** 2 - sdp ** 2, 1e-6))
            center = p.get('live_pts', p['eff_proj'])
            up = SWING_Z * sdp
            # Can't finish below zero, or below what's already on the board.
            down = min(up, center - ((p.get('actual') or 0.0) if p.get('game_state') == 'in' else 0.0))
            boom, bust = _cdf(d + sign * up, rest), _cdf(d - sign * down, rest)
            swing.append({'player': p, 'side': side, 'boom': round(center + up, 1), 'bust': round(center - down, 1),
                          'win_boom': boom, 'win_bust': bust, 'lever': abs(boom - bust)})
    swing.sort(key=lambda x: -x['lever'])
    return {'battles': battles, 'holes': holes, 'win_if_fixed': win_if_fixed, 'win': _cdf(d, spread),
            'swing': swing[:3], 'left_mine': _left(decisions['starters_best']), 'left_theirs': _left(opp_starters),
            'week_mine': round(sum(p.get('live_pts', p['eff_proj']) for p in decisions['starters_best']), 1),
            'week_theirs': round(sum(p.get('live_pts', p['eff_proj']) for p in opp_starters), 1)}


def _team_view(raw, settings, slot_counts, teams, mine, league_id, season, week, schedule, now_ms,
               weeks=None, future=None, fas=None, states=None, market=None):
    weeks, future, fas, states = weeks or [week], future or {}, fas or [], states or {}
    players = parse_roster(mine, season, week, schedule, now_ms, market)
    decisions = build_decisions(players, slot_counts)
    _attach_weekly(players, season, week, weeks, schedule, future)
    _attach_live(players, states)

    opp = None
    opp_id, matchup_weeks, played = _matchup(raw, mine['id'], week)
    matchup_weeks = [w for w in matchup_weeks if w in weeks or w < week] or [week]
    opp_team = next((t for t in teams if t['id'] == opp_id), None)
    if opp_team:
        opp_players = parse_roster(opp_team, season, week, schedule, now_ms, market)
        _attach_weekly(opp_players, season, week, weeks, schedule, future)
        _attach_live(opp_players, states)
        opp_starters = [p for p in opp_players if p['slot'] not in BENCH_SLOTS]
        o_pts, o_sd = _matchup_total(opp_players, opp_starters, week, matchup_weeks, slot_counts, played.get(opp_id, {}))
        now_pts, now_sd = _matchup_total(players, decisions['starters_now'], week, matchup_weeks, slot_counts, played.get(mine['id'], {}))
        best_pts, best_sd = _matchup_total(players, decisions['starters_best'], week, matchup_weeks, slot_counts, played.get(mine['id'], {}))
        cdf = lambda d, s: 0.5 * (1 + math.erf(d / (s or 1.0) / math.sqrt(2)))
        started = lambda ps: [p for p in ps if p.get('game_state') in ('in', 'post')]
        opp = {'name': _team_name(opp_team), 'proj': round(o_pts, 1), 'my_proj': round(best_pts, 1),
               'players': opp_players, 'starter_ids': [p['id'] for p in opp_starters],
               'my_now_proj': round(now_pts, 1),
               # Real points scored so far this matchup (earlier weeks + games played this week).
               'my_score': round(sum(played.get(mine['id'], {}).get(w, 0) for w in matchup_weeks if w < week)
                                 + sum(p.get('actual') or 0 for p in started(decisions['starters_now'])), 1),
               'opp_score': round(sum(played.get(opp_id, {}).get(w, 0) for w in matchup_weeks if w < week)
                                  + sum(p.get('actual') or 0 for p in started(opp_starters)), 1),
               'live': any(p.get('game_state') == 'in' for p in decisions['starters_now'] + opp_starters),
               'started': any(p.get('game_state') in ('in', 'post') for p in decisions['starters_now'] + opp_starters),
               'weeks': matchup_weeks,
               'win_now': cdf(now_pts - o_pts, math.hypot(now_sd, o_sd)),
               'win_best': cdf(best_pts - o_pts, math.hypot(best_sd, o_sd))}
        # Each move on its own: the current lineup with just this swap made.
        for s in decisions['swaps']:
            if not s['in']:
                continue
            lineup = [p for p in decisions['starters_now'] if p is not s['out']] + [s['in']]
            pts, sdv = _matchup_total(players, lineup, week, matchup_weeks, slot_counts, played.get(mine['id'], {}))
            s['win_before'], s['win_after'] = opp['win_now'], cdf(pts - o_pts, math.hypot(sdv, o_sd))
        opp['scout'] = scout(decisions, opp_players, opp_starters, slot_counts,
                             lambda lineup: _matchup_total(opp_players, lineup, week, matchup_weeks, slot_counts,
                                                           played.get(opp_id, {})),
                             best_pts, best_sd, o_pts, o_sd)
    remaining_matchup = [w for w in matchup_weeks if w >= week]
    rec = ((mine.get('record') or {}).get('overall') or {})
    return {
        'id': league_id, 'key': f"{league_id}-{mine['id']}", 'name': settings.get('name') or f'League {league_id}',
        'team_name': _team_name(mine), 'team_id': mine['id'],
        'record': f"{rec.get('wins', 0)}-{rec.get('losses', 0)}" + (f"-{rec['ties']}" if rec.get('ties') else ''),
        'espn_url': LEAGUE_URL.format(league=league_id, team=mine['id']),
        'players': players, 'opponent': opp, **decisions,
        'game_time': game_time_calls(players, now_ms, {r['player']['id']: r['slot'] for r in decisions['rows'] if r['player']}),
        'weeks': weeks, 'matchup_weeks': remaining_matchup,
        'pickups': score_pickups(players, fas, slot_counts, weeks, remaining_matchup),
        'available': best_available(fas, remaining_matchup),
    }


def load_all(season, week=None, pickups=True):
    """(week, [team view or {'id', 'key', 'error'}]) for every team the
    configured logins own, leagues fetched in parallel."""
    cfg = config()
    if not cfg['leagues']:
        return week, []
    week = week or current_week(season)
    schedule = pro_schedule(season)

    def one(lid):
        try:
            return load_league(lid, season, week, cfg, schedule, pickups=pickups)
        except LeagueError as e:
            return [{'id': lid, 'key': lid, 'error': str(e)}]
        except Exception as e:  # malformed response, etc.
            return [{'id': lid, 'key': lid, 'error': f'Something went wrong reading this league ({e.__class__.__name__}).'}]

    with ThreadPoolExecutor(max_workers=len(cfg['leagues'])) as pool:
        return week, [team for teams in pool.map(one, cfg['leagues']) for team in teams]
