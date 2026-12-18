import time
import requests
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from dt_fmt import fmt as _fmt
import odds_api
import injuries_api
import nhl_model
import hockey_total_model
import nhl_boxscore_api
import nhl_stats_db
import nhl_player_model
import nhl_ensemble_model
import spread_proxy

_ET = ZoneInfo('America/New_York')

def _today_et():
    return datetime.now(_ET).strftime('%Y-%m-%d')

NHL_API = "https://api-web.nhle.com/v1"

_cache = {}
_TTL = {
    'schedule': 1800,   # 30 min
    'standings': 3600,  # 1 hour
    'recent':   3600,   # 1 hour
    'goalie':   21600,  # 6 hours
    'prior_season_stats': 24 * 3600,
    'player_grades': 180,
}

# Below this many current-season games played, a team's points%/split/gf-ga
# factors are blended with its final prior-season numbers — same fix and
# reasoning as nfl_api.EARLY_SEASON_GAMES. /standings/now already falls
# back to last season's full table until the new season's rows appear (see
# build_schedule_context's _fresh() below), which covers the pure-offseason
# case, but once the new season starts posting real rows, a team's very
# first few games are just as small-sample-noisy as any other sport's
# week 1 — this covers that gap with a proper weighted blend instead of a
# hard cutover.
EARLY_SEASON_GAMES = 4


def _get_nhl_season_start_year():
    """Calendar year the current (or most recently started) NHL season
    began in — e.g. 2026 for the 2026-27 season, which starts Oct 2026.
    New season prep (camps/preseason) begins in Sept."""
    today = datetime.now(_ET).date()
    return today.year if today.month >= 8 else today.year - 1


# Set True (via app.py's _cache_only() context manager) to make _cached_get
# serve whatever's already cached, however stale, instead of ever blocking on
# a live fetch — used by the Tonight hub, which just needs a fast best-effort
# summary and shouldn't pay the cost of this module's full live pipeline.
_CACHE_ONLY = False


def _cached_get(url, key, ttl):
    now = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if _CACHE_ONLY or now - ts < ttl:
            return data
    if _CACHE_ONLY:
        return None
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = odds_api.stamp_fetched(r.json(), now)
    except Exception:
        return _cache[key][0] if key in _cache else None
    _cache[key] = (data, now)
    return data


def _cached_compute(key, ttl, compute_fn):
    """TTL memoization for pure-Python/DB-backed computations, as opposed to
    _cached_get's HTTP fetches — shares the same _cache dict/namespace.
    Used around the skater/goalie grade pipeline (a DB query plus
    aggregation per team, run twice per game — once per build_schedule_
    context call) so repeat requests (the Tonight hub's per-sport fetch,
    back-to-back page loads, etc.) don't redo it from scratch. A few
    minutes of staleness is fine: the underlying box scores only change
    when a game finishes, at most a handful of times a day."""
    now = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if now - ts < ttl:
            return data
    data = compute_fn()
    _cache[key] = (data, now)
    return data


def _period_label(pd):
    ptype = (pd or {}).get('periodType', 'REG')
    if ptype == 'SO':
        return 'Shootout'
    if ptype == 'OT':
        return 'OT'
    num = (pd or {}).get('number')
    return f"P{num}" if num else ''


def _live_clock_map():
    """{game_id: 'P2 · 13:48'} for in-progress games. The schedule endpoint
    carries the period but no clock; scoreboard/now has both, so live cards
    combine them. Short cache since the clock changes every second."""
    data = _cached_get(f"{NHL_API}/scoreboard/now", 'nhl_scoreboard_now', 15)
    out = {}
    for day in (data or {}).get('gamesByDate', []):
        for g in day.get('games', []):
            if g.get('gameState') not in ('LIVE', 'CRIT'):
                continue
            label = _period_label(g.get('periodDescriptor'))
            clock = g.get('clock') or {}
            if label == 'Shootout':
                text = label
            elif clock.get('inIntermission'):
                text = f"{label} · INT" if label else 'INT'
            elif clock.get('timeRemaining'):
                text = f"{label} · {clock['timeRemaining']}" if label else clock['timeRemaining']
            else:
                text = label
            out[g.get('id')] = text
    return out


def _get_schedule_raw(target_date=None):
    """NHL's /schedule/now returns a rolling 'gameWeek' window centered on
    today; /schedule/{date} returns the same shape but centered on that date
    instead, so a specific day just needs a different endpoint, not a filter.

    Cache key is always keyed off the resolved date (today's ET date when
    target_date is omitted), not 'now' — so a no-arg call (the cache warmer)
    and an explicit-today call (the Tonight hub, /nhl itself) share one
    cache entry instead of two. They used to diverge: the warmer's startup
    fetch populated 'nhl_sched_now' while the hub's cache-only lookup read
    'nhl_sched_{today}', which the warmer never touched — so the Tonight hub
    stayed empty for NHL after every restart until someone visited /nhl and
    populated the dated key themselves."""
    today = _today_et()
    if target_date and target_date != today:
        return _cached_get(f"{NHL_API}/schedule/{target_date}", f'nhl_sched_{target_date}', _TTL['schedule'])
    return _cached_get(f"{NHL_API}/schedule/now", f'nhl_sched_{today}', _TTL['schedule'])


def _full_team_name(team_data):
    """Reconstructs the "City Name" team name (e.g. "Pittsburgh Penguins")
    from the NHL schedule endpoint's team object, which — unlike the
    standings endpoint _build_team_info() reads its 'name' from — has no
    combined 'name' field, only 'placeName' + 'commonName'. Without this,
    get_live_scores()/get_live_game_states() silently fell back to the bare
    abbreviation (e.g. "PIT") for their game_key, which never matched the
    full-name game_key OpenBet rows are stored under (from
    _build_team_info's 'name', built at bet-placement time via
    _match_open_bets_to_games / add_open) — so the live scoreboard (and its
    team logos) never rendered for any NHL open bet."""
    place  = team_data.get('placeName', {}).get('default', '')
    common = team_data.get('commonName', {}).get('default', '')
    name = f"{place} {common}".strip()
    return name or team_data.get('abbrev', '')


def get_live_scores(date_str=None):
    """
    Returns {game_key: score_dict} for NHL games on `date_str` (YYYY-MM-DD ET,
    defaults to today) with a 2-min cache. Passing a past date lets an open bet
    from a prior day keep showing its final score until the bet is closed.
    """
    from odds_api import _normalize
    target = date_str or datetime.now(_ET).strftime('%Y-%m-%d')
    url    = f"{NHL_API}/schedule/now" if not date_str else f"{NHL_API}/schedule/{target}"
    data   = _cached_get(url, f'nhl_scores_{target}', 120)
    scores = {}
    if not data:
        return scores
    clocks = _live_clock_map()
    for day in data.get('gameWeek', []):
        if day.get('date') != target:
            continue
        for game in day.get('games', []):
            a_data = game.get('awayTeam', {})
            h_data = game.get('homeTeam', {})
            h_name = _full_team_name(h_data)
            a_name = _full_team_name(a_data)
            gk     = f"{_normalize(h_name)}_{_normalize(a_name)}"
            state  = game.get('gameState', '')
            if state in ('LIVE', 'CRIT'):
                status = 'Live'
            elif state in ('FINAL', 'OFF'):
                status = 'Final'
            else:
                status = 'Preview'
            period = None
            if status == 'Live':
                period = clocks.get(game.get('id')) or _period_label(game.get('periodDescriptor')) or None
            elif status == 'Final':
                pd    = game.get('periodDescriptor', {})
                ptype = pd.get('periodType', 'REG')
                period = 'Final/OT' if ptype == 'OT' else ('Final/SO' if ptype == 'SO' else 'Final')
            scores[gk] = {
                'status':     status,
                'away_abbr':  a_data.get('abbrev', ''),
                'home_abbr':  h_data.get('abbrev', ''),
                'away_logo':  f"https://assets.nhle.com/logos/nhl/svg/{a_data.get('abbrev', '')}_light.svg" if a_data.get('abbrev') else None,
                'home_logo':  f"https://assets.nhle.com/logos/nhl/svg/{h_data.get('abbrev', '')}_light.svg" if h_data.get('abbrev') else None,
                'away_score': a_data.get('score'),
                'home_score': h_data.get('score'),
                'period':     period,
            }
    return scores


def get_live_game_states(date_str=None):
    """
    Returns {game_key: state_dict} for NHL games on `date_str` (defaults to
    today, ET) — status, score, and a period/clock text — matching what the
    /nhl schedule page's game cards render server-side. Reuses
    get_live_scores()'s 2-min cache (same NHL API call) so polling the page
    adds no extra API traffic.
    """
    from odds_api import _normalize
    target = date_str or datetime.now(_ET).strftime('%Y-%m-%d')
    url    = f"{NHL_API}/schedule/now" if not date_str else f"{NHL_API}/schedule/{target}"
    data   = _cached_get(url, f'nhl_scores_{target}', 120)
    states = {}
    if not data:
        return states
    clocks = _live_clock_map()
    for day in data.get('gameWeek', []):
        if day.get('date') != target:
            continue
        for game in day.get('games', []):
            a_data = game.get('awayTeam', {})
            h_data = game.get('homeTeam', {})
            h_name = _full_team_name(h_data)
            a_name = _full_team_name(a_data)
            gk     = f"{_normalize(h_name)}_{_normalize(a_name)}"
            state  = game.get('gameState', '')
            if state in ('LIVE', 'CRIT'):
                status = 'Live'
            elif state in ('FINAL', 'OFF'):
                status = 'Final'
            else:
                status = 'Preview'
            clock_text = None
            if status == 'Live':
                clock_text = clocks.get(game.get('id')) or _period_label(game.get('periodDescriptor')) or None
            states[gk] = {
                'status':     status,
                'away_score': a_data.get('score'),
                'home_score': h_data.get('score'),
                'live_state': {'clock_text': clock_text} if status == 'Live' else None,
            }
    return states


def _get_standings_map():
    """Returns {abbrev: standings_row} for all NHL teams."""
    data = _cached_get(f"{NHL_API}/standings/now", 'nhl_standings', _TTL['standings'])
    result = {}
    if not data:
        return result
    for row in data.get('standings', []):
        abbrev = row.get('teamAbbrev', {}).get('default', '')
        if abbrev:
            result[abbrev] = row
    return result


def _get_prior_season_standings(season_start_year):
    """Final standings from the season that ended the spring of
    `season_start_year` (e.g. season_start_year=2026 -> the 2025-26 season,
    Oct 2025-Apr 2026). Unlike the ESPN sports' _get_prior_season_team_stats
    (which replays a full game log to reconstruct final win/loss/ppg), the
    NHL API's /standings/{date} endpoint already returns a complete
    aggregated snapshot for any date in one call — April 15 of
    season_start_year reliably lands after the regular season's last games
    but before the standings page resets for playoffs. Used to blend in
    prior-season signal for early-current-season games — see
    EARLY_SEASON_GAMES."""
    key = f'nhl_prior_standings_{season_start_year}'
    now_ts = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if now_ts - ts < _TTL['prior_season_stats']:
            return data

    date = f'{season_start_year}-04-15'
    data = _cached_get(f"{NHL_API}/standings/{date}",
                        f'nhl_standings_prior_{season_start_year}', _TTL['prior_season_stats'])
    result = {}
    if data:
        for row in data.get('standings', []):
            abbrev = row.get('teamAbbrev', {}).get('default', '')
            if abbrev:
                result[abbrev] = row
    _cache[key] = (result, now_ts)
    return result


def _apply_prior_season_blend(team_info, side, prior_standings):
    """When a team has played fewer than EARLY_SEASON_GAMES games this
    season, blend its current-season points%/split%/goals-for-against per
    game with last season's final numbers, weighted toward current-season
    data as more of it accumulates. Sets 'blend_*' keys consumed by
    nhl_model.predict(); leaves the raw wins/losses/gf_pg fields untouched
    so the game card still displays the team's actual current-season
    record. Mirrors nfl_api._apply_prior_season_blend, adapted for NHL's
    points-percentage (an OT loss is a half-win) and home/road-split naming."""
    cur_games = team_info.get('wins', 0) + team_info.get('losses', 0) + (team_info.get('ot_losses') or 0)
    if cur_games >= EARLY_SEASON_GAMES:
        return
    prior = prior_standings.get(team_info.get('abbrev', ''))
    if not prior:
        return

    w = cur_games / EARLY_SEASON_GAMES  # weight given to current-season data

    cur_pp = nhl_model._points_pct(team_info.get('wins', 0), team_info.get('losses', 0),
                                    team_info.get('ot_losses', 0))
    prior_gp = prior.get('wins', 0) + prior.get('losses', 0) + prior.get('otLosses', 0)
    prior_pp = ((prior.get('wins', 0) * 2 + prior.get('otLosses', 0)) / (prior_gp * 2)) if prior_gp else 0.5
    team_info['blend_points_pct'] = w * cur_pp + (1 - w) * prior_pp

    cur_split_total = team_info.get('split_w', 0) + team_info.get('split_l', 0)
    cur_split_pct = team_info['split_w'] / cur_split_total if cur_split_total else 0.5
    if side == 'home':
        prior_split_w = prior.get('homeWins', 0)
        prior_split_l = prior.get('homeLosses', 0) + prior.get('homeOtLosses', 0)
    else:
        prior_split_w = prior.get('roadWins', 0)
        prior_split_l = prior.get('roadLosses', 0) + prior.get('roadOtLosses', 0)
    prior_split_total = prior_split_w + prior_split_l
    prior_split_pct = prior_split_w / prior_split_total if prior_split_total else 0.5
    team_info['blend_split_pct'] = w * cur_split_pct + (1 - w) * prior_split_pct

    prior_gp_total = prior.get('gamesPlayed') or 1
    prior_gf_pg = prior.get('goalFor', 0) / prior_gp_total
    prior_ga_pg = prior.get('goalAgainst', 0) / prior_gp_total
    cur_gf = team_info.get('gf_pg')
    if cur_gf is not None:
        team_info['blend_gf_pg'] = w * cur_gf + (1 - w) * prior_gf_pg
    cur_ga = team_info.get('ga_pg')
    if cur_ga is not None:
        team_info['blend_ga_pg'] = w * cur_ga + (1 - w) * prior_ga_pg


def _get_recent_form_map():
    """Query past 3 weeks of completed games and build team form sequences
    plus each team's most recent game date (for back-to-back detection)."""
    today = datetime.now(timezone.utc)
    past_dates = [
        (today - timedelta(weeks=i)).strftime('%Y-%m-%d')
        for i in range(1, 4)
    ]

    def _fetch_week(date):
        return _cached_get(f"{NHL_API}/schedule/{date}", f'nhl_sched_{date}', _TTL['recent'])

    all_games = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = {ex.submit(_fetch_week, d): d for d in past_dates}
        for future in as_completed(futures):
            try:
                data = future.result()
                if data:
                    for day in data.get('gameWeek', []):
                        for game in day.get('games', []):
                            if game.get('gameState') in ('FINAL', 'OFF'):
                                all_games.append((day['date'], game))
            except Exception:
                pass

    form = {}
    last_game_date = {}
    for game_date, game in sorted(all_games, key=lambda x: x[0]):
        away = game.get('awayTeam', {})
        home = game.get('homeTeam', {})
        a_ab = away.get('abbrev', '')
        h_ab = home.get('abbrev', '')
        a_s  = away.get('score', 0) or 0
        h_s  = home.get('score', 0) or 0
        if a_ab:
            form.setdefault(a_ab, []).append('W' if a_s > h_s else 'L')
            last_game_date[a_ab] = game_date
        if h_ab:
            form.setdefault(h_ab, []).append('W' if h_s > a_s else 'L')
            last_game_date[h_ab] = game_date

    return {ab: results[-10:] for ab, results in form.items()}, last_game_date


def _rest_days(last_game_date, abbrev, today_str):
    gdate = last_game_date.get(abbrev)
    if not gdate:
        return None
    try:
        last = datetime.strptime(gdate, '%Y-%m-%d').date()
        curr = datetime.strptime(today_str, '%Y-%m-%d').date()
        return (curr - last).days
    except Exception:
        return None


ESPN_NHL_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"

# ESPN's team abbreviation doesn't always match the official NHL API's own
# (confirmed live: ESPN uses 2-letter 'NJ'/'LA' where the NHL API uses
# 'NJD'/'LAK') — this maps ESPN's spelling to the NHL API's so the
# frozenset join in _get_espn_event_map() below actually lines up. Add to
# this as any other mismatches turn up; most team codes already match
# ('TOR', 'BOS', etc. confirmed identical across both).
_ESPN_TO_NHL_ABBREV = {'NJ': 'NJD', 'LA': 'LAK', 'SJ': 'SJS', 'TB': 'TBL'}


def _fetch_espn_nhl_events(date_str):
    """ESPN hockey scoreboard events for `date_str` (YYYY-MM-DD ET) — the
    shared fetch behind _get_espn_event_map() (team-id bridging) and
    odds_api.get_odds_map('nhl') (DraftKings spread/moneyline), so both
    reuse one cached request instead of two."""
    date_compact = date_str.replace('-', '')
    data = _cached_get(f"{ESPN_NHL_SCOREBOARD}?dates={date_compact}&limit=100",
                        f'espn_nhl_sched_{date_str}', _TTL['schedule'])
    return (data or {}).get('events', [])


def _get_espn_event_map(date_str, events=None):
    """Returns {frozenset({home_abbrev, away_abbrev}): {'event_id',
    'home_id', 'away_id'}} from ESPN's hockey scoreboard for `date_str`
    (YYYY-MM-DD ET), keyed by the official NHL API's OWN abbreviation
    spelling (via _ESPN_TO_NHL_ABBREV above) so it joins cleanly against
    this module's existing a_ab/h_ab.

    This module's own game identity comes entirely from the official NHL
    API (NHL_API above) — a different id space than ESPN's, which is what
    the local stats warehouse (nhl_stats_db.py) and injury data
    (nhl_boxscore_api.py) are built from, same as every other sport in
    this app. Bridging the two by team abbreviation is this function's
    only job; everything downstream uses ESPN's ids once this lookup
    succeeds. {} (and the player-blend block that depends on it degrades
    to team-only) if ESPN's scoreboard has nothing for this date."""
    if events is None:
        events = _fetch_espn_nhl_events(date_str)
    out = {}
    for event in events:
        comp = event.get('competitions', [{}])[0]
        tmap = {c.get('homeAway'): c for c in comp.get('competitors', [])}
        home_c, away_c = tmap.get('home', {}), tmap.get('away', {})
        h_ab = (home_c.get('team') or {}).get('abbreviation', '')
        a_ab = (away_c.get('team') or {}).get('abbreviation', '')
        if not h_ab or not a_ab:
            continue
        h_ab = _ESPN_TO_NHL_ABBREV.get(h_ab, h_ab)
        a_ab = _ESPN_TO_NHL_ABBREV.get(a_ab, a_ab)
        out[frozenset({h_ab, a_ab})] = {
            'event_id': event.get('id'),
            'home_id':  (home_c.get('team') or {}).get('id'),
            'away_id':  (away_c.get('team') or {}).get('id'),
            'season_type': event.get('season', {}).get('type'),
        }
    return out


def probable_goalies(date_str):
    """{NHL API team abbrev: {'name', 'status'}} for `date_str`'s probable
    starting goalies from ESPN's scoreboard ('Confirmed' or 'Expected'),
    off the same cached fetch as the odds. {} when ESPN hasn't posted them."""
    out = {}
    for event in _fetch_espn_nhl_events(date_str):
        for c in (event.get('competitions') or [{}])[0].get('competitors', []):
            ab = (c.get('team') or {}).get('abbreviation', '')
            for p in c.get('probables') or []:
                if p.get('name') == 'probableStartingGoalie' and (p.get('athlete') or {}).get('displayName'):
                    out[_ESPN_TO_NHL_ABBREV.get(ab, ab)] = {'name': p['athlete']['displayName'],
                                                           'status': (p.get('status') or {}).get('name')}
    return out


def _get_team_goalie(abbrev):
    data = _cached_get(f"{NHL_API}/club-stats/{abbrev}/now", f'nhl_goalie_{abbrev}', _TTL['goalie'])
    if not data:
        return None
    goalies = data.get('goalies', [])
    if not goalies:
        return None
    goalies.sort(key=lambda g: g.get('gamesStarted', 0), reverse=True)
    g     = goalies[0]
    fname = g.get('firstName', {}).get('default', '')
    lname = g.get('lastName', {}).get('default', '')
    sv    = g.get('savePercentage', 0) or 0
    gaa   = g.get('goalsAgainstAverage', 0) or 0
    wins  = g.get('wins', 0)
    loss  = g.get('losses', 0)
    otl   = g.get('overtimeLosses', 0)
    return {
        'name':   f"{fname} {lname}".strip(),
        'sv_pct': f"{sv:.3f}",
        'gaa':    f"{gaa:.2f}",
        'record': f"{wins}-{loss}-{otl}",
    }


def _build_team_info(team_data, side, standings, form, goalie, rest_days=None, fresh_record=True,
                      prior_standings=None):
    abbrev = team_data.get('abbrev', '')
    st     = standings.get(abbrev, {})
    gp     = st.get('gamesPlayed', 1) or 1

    if side == 'home':
        split_w = st.get('homeWins', 0)
        split_l = st.get('homeLosses', 0) + st.get('homeOtLosses', 0)
        split_label = 'Home'
    else:
        split_w = st.get('roadWins', 0)
        split_l = st.get('roadLosses', 0) + st.get('roadOtLosses', 0)
        split_label = 'Away'

    info = {
        'abbrev':      abbrev,
        'logo_url':    f'https://assets.nhle.com/logos/nhl/svg/{abbrev}_light.svg',
        'name':        st.get('teamName', {}).get('default', abbrev),
        'wins':        st.get('wins', 0),
        'losses':      st.get('losses', 0),
        'ot_losses':   st.get('otLosses', 0),
        # Display record. wins/losses above stay as last season's numbers (the model
        # uses them as a prior); the card shows 0-0-0 until standings are for this season.
        'rec_w':       st.get('wins', 0) if fresh_record else 0,
        'rec_l':       st.get('losses', 0) if fresh_record else 0,
        'rec_otl':     st.get('otLosses', 0) if fresh_record else 0,
        'split_w':     split_w,
        'split_l':     split_l,
        'split_label': split_label,
        'side':        side,
        'form':        form.get(abbrev, []),
        'score':       team_data.get('score'),
        'goalie':      goalie,
        'gf_pg':       round(st.get('goalFor', 0) / gp, 2),
        'ga_pg':       round(st.get('goalAgainst', 0) / gp, 2),
        'l10':         f"{st.get('l10Wins',0)}-{st.get('l10Losses',0)}-{st.get('l10OtLosses',0)}",
        'rest_days':   rest_days,
    }
    if prior_standings:
        _apply_prior_season_blend(info, side, prior_standings)
    return info


def get_today_game_count():
    """Cheap today's-game count for the sport-chip badge — reuses the same
    cached raw schedule fetch as build_schedule_context() without paying for
    any of its standings/form/odds/injury enrichment."""
    today = _today_et()
    data = _get_schedule_raw()
    if not data:
        return 0
    for day in data.get('gameWeek', []):
        if day.get('date') == today:
            return len(day.get('games', []))
    return 0


def get_season_phase():
    """Current NHL season phase ('preseason'/'regular'/'postseason'), or
    None on fetch failure/unknown. Reuses the same cached ESPN scoreboard
    fetch _get_espn_event_map() makes for today (same cache key) — no extra
    request in the common case. ESPN's leagues[0].season.type: 1=preseason,
    2=regular, 3=postseason."""
    today_str = _today_et()
    date_compact = today_str.replace('-', '')
    data = _cached_get(f"{ESPN_NHL_SCOREBOARD}?dates={date_compact}&limit=100",
                        f'espn_nhl_sched_{today_str}', _TTL['schedule'])
    if not data:
        return None
    try:
        t = data['leagues'][0]['season']['type']['type']
    except (KeyError, IndexError, TypeError):
        return None
    # Outside the season's own date window (ESPN keeps showing last season's
    # regular-season type until the next one is posted) or type 4 is the
    # offseason: an explicit value, so a fetch failure (None) never hides a sport.
    season = data['leagues'][0]['season']
    start, end, today = (season.get('startDate') or '')[:10], (season.get('endDate') or '')[:10], _today_et()
    if t == 4 or (start and end and not start <= today <= end):
        return 'offseason'
    return {1: 'preseason', 2: 'regular', 3: 'postseason'}.get(t)


def _get_period_linescore(game_id):
    """Period-by-period goals for one game from the gamecenter boxscore
    endpoint — only meaningful once a game has started, and this is a
    per-game call (not covered by the schedule/now cache), so callers
    should only fetch it for Live/Final games. Tries the couple of key
    paths NHL's api-web has used for this and fails soft to None (linescore
    just won't render) rather than break the page if the shape drifts."""
    if not game_id:
        return None
    data = _cached_get(f"{NHL_API}/gamecenter/{game_id}/boxscore", f'nhl_box_{game_id}', 60)
    if not data:
        return None
    try:
        by_period = (data.get('boxscore') or {}).get('linescore', {}).get('byPeriod')
        if not by_period:
            by_period = data.get('linescore', {}).get('byPeriod')
        if not by_period:
            return None

        def _val(v):
            return int(v) if v is not None else None

        periods = []
        for i, p in enumerate(by_period):
            pd = p.get('periodDescriptor', {}) or {}
            ptype = pd.get('periodType', 'REG')
            num   = pd.get('number', i + 1)
            if ptype == 'OT':
                label = 'OT'
            elif ptype == 'SO':
                label = 'SO'
            else:
                label = str(num)
            periods.append({'label': label, 'away': _val(p.get('away')), 'home': _val(p.get('home'))})
        # Pad to at least 3 regulation periods so the table doesn't jump
        # around mid-game, matching the padding _parse_linescores() does
        # for the other sports.
        reg = [p for p in periods if p['label'] not in ('OT', 'SO')]
        ot  = [p for p in periods if p['label'] in ('OT', 'SO')]
        while len(reg) < 3:
            reg.append({'label': str(len(reg) + 1), 'away': None, 'home': None})
        periods = reg + ot
        return periods or None
    except Exception:
        return None


def build_schedule_context(target_date=None):
    """Returns target_date's (default today, YYYY-MM-DD ET) NHL games ready
    for the template."""
    from odds_api import _normalize
    raw        = _get_schedule_raw(target_date)
    standings  = _get_standings_map()
    prior_standings = _get_prior_season_standings(_get_nhl_season_start_year())
    form, last_game_date = _get_recent_form_map()
    injury_map = injuries_api.get_injury_map('nhl')
    if not raw:
        return []

    today_str = target_date or _today_et()
    espn_events = _fetch_espn_nhl_events(today_str)
    odds_map   = odds_api.get_odds_map('nhl', events=espn_events)
    espn_map = _get_espn_event_map(today_str, events=espn_events)
    today_games = []
    for day in raw.get('gameWeek', []):
        if day.get('date') == today_str:
            today_games = day.get('games', [])
            break

    if not today_games:
        return []

    # Collect team abbrevs for parallel goalie fetching
    abbrevs = set()
    for game in today_games:
        abbrevs.add(game.get('awayTeam', {}).get('abbrev', ''))
        abbrevs.add(game.get('homeTeam', {}).get('abbrev', ''))
    abbrevs.discard('')

    goalies = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = {ex.submit(_get_team_goalie, ab): ab for ab in abbrevs}
        for future in as_completed(futures):
            ab = futures[future]
            try:
                goalies[ab] = future.result()
            except Exception:
                goalies[ab] = None

    live_clocks = _live_clock_map()
    games = []
    for game in today_games:
        state = game.get('gameState', '')
        if state in ('LIVE', 'CRIT'):
            status = 'Live'
        elif state in ('FINAL', 'OFF'):
            status = 'Final'
        else:
            status = 'Preview'

        a_data = game.get('awayTeam', {})
        h_data = game.get('homeTeam', {})
        a_ab   = a_data.get('abbrev', '')
        h_ab   = h_data.get('abbrev', '')

        # /standings/now still returns last season's final table during the
        # preseason (gameType 1) — don't show those as the teams' current records.
        game_season = game.get('season')
        def _fresh(ab):
            if game.get('gameType') == 1:
                return False
            sid = standings.get(ab, {}).get('seasonId')
            return not (sid and game_season and str(sid) != str(game_season))
        away = _build_team_info(a_data, 'away', standings, form, goalies.get(a_ab),
                                 _rest_days(last_game_date, a_ab, today_str), _fresh(a_ab), prior_standings)
        home = _build_team_info(h_data, 'home', standings, form, goalies.get(h_ab),
                                 _rest_days(last_game_date, h_ab, today_str), _fresh(h_ab), prior_standings)

        # Inject injury status onto goalie info
        for team in (away, home):
            if team.get('goalie') and team['goalie'].get('name'):
                team['goalie']['injury'] = injury_map.get(team['goalie']['name'].lower())

        game_odds = odds_api.lookup_game_odds(odds_map, home['name'], away['name'],
                                               game_date=game.get('startTimeUTC', '')[:13] or None)

        # Run the model
        try:
            market_home_prob = game_odds.get('home_implied') if game_odds else None
            model = nhl_model.predict(home, away, game_time_utc=game.get('startTimeUTC', ''),
                                       market_home_prob=market_home_prob)
            model['factors'].sort(key=lambda f: abs(f[1]), reverse=True)
        except Exception:
            model = None

        # Blend in the skater+goalie signal (nhl_player_model.py) via the
        # fitted weights in nhl_ensemble_model.py — see
        # nhl_ensemble_bootstrap.py for the backtest behind this. Needs an
        # ESPN event id (this module's own game identity comes from the
        # official NHL API, a different id space — see _get_espn_event_map()'s
        # docstring), so the whole block is a no-op (degrades cleanly to the
        # team-only model) whenever that bridge lookup doesn't find a match.
        espn_info = espn_map.get(frozenset({a_ab, h_ab}))
        if model is not None and espn_info is not None:
            try:
                event_id = espn_info['event_id']
                espn_home_id, espn_away_id = espn_info['home_id'], espn_info['away_id']
                team_prob = model['home_prob']

                # Persist today's injury report — DB-checked BEFORE the
                # live fetch now (not just before the write), so a page
                # render no longer hits ESPN at all once today's snapshot
                # exists for both teams. The live nhl_boxscore_api.get_
                # injuries() call only happens on the first render of the
                # day (or whichever request/cron tick gets there first);
                # every subsequent render this same day — including all
                # user page loads — reads purely from the DB via
                # get_unavailable_player_ids() in _grades() below. In
                # practice the first fetch each day happens from app.py's
                # 8am-20pm _warm_all_caches cron (which calls this same
                # build_schedule_context()), well before most user traffic.
                needs_fetch = any(
                    tid and not nhl_stats_db.has_injury_snapshot(tid, today_str)
                    for tid in (espn_home_id, espn_away_id))
                if needs_fetch:
                    injuries_by_team = nhl_boxscore_api.get_injuries(event_id)
                    for tid in (espn_home_id, espn_away_id):
                        if tid and not nhl_stats_db.has_injury_snapshot(tid, today_str):
                            nhl_stats_db.ingest_injury_report(tid, injuries_by_team.get(tid, []), today_str)

                def _grades(team_id):
                    def _compute():
                        games_with_players = nhl_stats_db.get_team_games_with_players_db(
                            team_id, before_date=today_str)
                        if not games_with_players:
                            return None, None
                        unavailable_ids = nhl_stats_db.get_unavailable_player_ids(team_id, today_str)
                        skater = nhl_player_model.compute_skater_grade(games_with_players)
                        goalie = nhl_player_model.compute_goalie_grade_excluding(games_with_players, unavailable_ids)
                        return skater, goalie
                    return _cached_compute(f'nhl_grades_{team_id}_{today_str}',
                                            _TTL['player_grades'], _compute)

                home_skater, home_goalie = _grades(espn_home_id)
                away_skater, away_goalie = _grades(espn_away_id)
                player_pred = nhl_player_model.predict(home_skater, home_goalie, away_skater, away_goalie)

                ensemble = (nhl_ensemble_model.predict(team_prob, player_pred['home_prob'])
                            if player_pred else None)

                model['team_only_prob'] = team_prob
                model['player_prob']    = player_pred['home_prob'] if player_pred else None
                model['blended']        = ensemble is not None
                if ensemble:
                    model['home_prob'] = ensemble['home_prob']
                    model['away_prob'] = round(1.0 - ensemble['home_prob'], 4)

                # Once Final, persist this game's result + full box score —
                # reuses the boxscore fetch nhl_boxscore_api.get_live_boxscore()
                # makes (cached 600s), so this costs no extra API call beyond
                # the injury fetch above.
                if status == 'Final':
                    boxscore = nhl_boxscore_api.get_live_boxscore(event_id)
                    if boxscore:
                        game_type = nhl_stats_db.GAME_TYPE_BY_ESPN_SEASON_TYPE.get(
                            espn_info.get('season_type'), 'regular')
                        season = _get_nhl_season_start_year()
                        h_score = float(home['score']) if home.get('score') is not None else None
                        a_score = float(away['score']) if away.get('score') is not None else None
                        nhl_stats_db.ingest_team_game(
                            event_id, today_str, season, game_type,
                            espn_home_id, espn_away_id, home['name'], away['name'],
                            h_score, a_score)
                        nhl_stats_db.ingest_player_stats(
                            event_id, today_str, season, game_type,
                            espn_home_id, espn_away_id, boxscore)
            except Exception:
                model['blended'] = False

        # Opponent-adjusted goals total — see hockey_total_model.py. No new
        # fetch needed, GF/GA-per-game are already computed above for the
        # win-prob model. Uses blend_gf_pg/blend_ga_pg the same way
        # nhl_model.predict() does (falls back to raw gf_pg/ga_pg once a
        # team has played EARLY_SEASON_GAMES) — same fix as the other
        # sports' total_inputs blocks. total_inputs is stashed alongside
        # the projection so a future total-model recalibration can replay
        # this exact game.
        home_gf_pg = home.get('blend_gf_pg', home.get('gf_pg'))
        home_ga_pg = home.get('blend_ga_pg', home.get('ga_pg'))
        away_gf_pg = away.get('blend_gf_pg', away.get('gf_pg'))
        away_ga_pg = away.get('blend_ga_pg', away.get('ga_pg'))
        total_inputs = {
            'home_gf_pg': home_gf_pg, 'home_ga_pg': home_ga_pg,
            'away_gf_pg': away_gf_pg, 'away_ga_pg': away_ga_pg,
        }
        try:
            total_model = hockey_total_model.predict_total(
                home_gf_pg, home_ga_pg, away_gf_pg, away_ga_pg)
        except Exception:
            total_model = None

        # Playoff series context
        series_info = None
        ss = game.get('seriesStatus')
        if ss:
            top    = ss.get('topSeedTeamAbbrev', '')
            top_w  = ss.get('topSeedWins', 0)
            bot_w  = ss.get('bottomSeedWins', 0)
            bot    = h_ab if a_ab == top else a_ab
            needed = ss.get('neededToWin', 4)
            if top_w == needed or bot_w == needed:
                winner = top if top_w == needed else bot
                series_info = f"{winner} wins series {needed}-{min(top_w, bot_w)}"
            elif top_w > bot_w:
                series_info = f"{top} leads {top_w}–{bot_w}"
            elif bot_w > top_w:
                series_info = f"{bot} leads {bot_w}–{top_w}"
            else:
                series_info = f"Series tied {top_w}–{bot_w}"

        games.append({
            'game_id':       game.get('id'),
            'game_time_utc': game.get('startTimeUTC', ''),
            'status':        status,
            'venue':         game.get('venue', {}).get('default', ''),
            'away':          away,
            'home':          home,
            'series_info':   series_info,
            # api-web gameType: 1=preseason, 2=regular season, 3=playoffs.
            'is_preseason':  game.get('gameType') == 1,
            'live_clock':    (live_clocks.get(game.get('id')) or _period_label(game.get('periodDescriptor'))) if status == 'Live' else '',
            'sport':         'NHL',
            'model':         model,
            'total_model':   total_model,
            'total_inputs':  total_inputs,
            'odds':          game_odds,
            'bet_name':      f"{a_ab} @ {h_ab}",
            'game_key':      f"{_normalize(home['name'])}_{_normalize(away['name'])}",
            'linescore':     _get_period_linescore(game.get('id')) if status in ('Live', 'Final') else None,
        })

    date_display = _fmt(datetime.strptime(today_str, '%Y-%m-%d'), '%a, %b %-d')

    return [{'date': today_str, 'date_display': date_display, 'games': games}]
