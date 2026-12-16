import time
import requests
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, date as _date
from zoneinfo import ZoneInfo
from dt_fmt import fmt as _fmt
import odds_api
import odds_history
import nfl_model
import football_total_model
import nfl_stats_db
import nfl_boxscore_api
import nfl_playbyplay_api
import nfl_player_model
import nfl_ensemble_model
import market_anchor
import season_log_store

_ET = ZoneInfo('America/New_York')

def _today_et():
    return datetime.now(_ET).strftime('%Y-%m-%d')

def _event_date_et(date_str):
    """Convert an ESPN event's UTC ISO timestamp to its ET calendar date.
    Late kickoffs (8pm+ ET) land past midnight UTC, so comparing the raw
    UTC string against an ET date string (e.g. via startswith) misses them."""
    if not date_str:
        return ''
    try:
        dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        return dt.astimezone(_ET).strftime('%Y-%m-%d')
    except ValueError:
        return ''

ESPN_NFL         = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
ESPN_NFL_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"

_cache = {}
# scoreboard was 1800s (30 min) — far too stale for the new live game-state
# fields (quarter/clock/down/distance/possession) to mean anything on a
# manual "↻ Refresh" during a live game, since that link just re-requests
# this same cached page. 120s matches get_live_scores()'s existing TTL for
# the open-bets ticker, which already polls this same ESPN endpoint that
# often with no issues.
# summary (weather + injuries) doesn't need live-game freshness — 10 min
# is plenty and keeps this to one extra request per game per refresh cycle.
_TTL = {'scoreboard': 120, 'season_log': 3600, 'summary': 600, 'prior_season_stats': 24 * 3600,
        'player_grades': 180}


def _parse_linescores(comp, regulation_periods=4):
    """Quarter-by-quarter scoring from ESPN's per-competitor `linescores`
    array — only present once a game has started. Always includes all
    `regulation_periods` columns, padding not-yet-played quarters with None
    so the table doesn't jump around as the game progresses, plus an
    OT/OT2/... column for each overtime actually played. Values come back
    as floats from ESPN (e.g. 10.0) even though scores are always whole
    numbers — cast to int for display. Returns None pre-kickoff."""
    competitors = comp.get('competitors', [])
    home_ls = next((c.get('linescores') for c in competitors if c.get('homeAway') == 'home'), None) or []
    away_ls = next((c.get('linescores') for c in competitors if c.get('homeAway') == 'away'), None) or []
    if not home_ls and not away_ls:
        return None
    n = max(len(home_ls), len(away_ls), regulation_periods)

    def _val(arr, i):
        if i >= len(arr):
            return None
        v = arr[i].get('value')
        return int(v) if v is not None else None

    periods = []
    for i in range(n):
        if i < regulation_periods:
            label = str(i + 1)
        else:
            ot_num = i - regulation_periods + 1
            label = 'OT' if ot_num == 1 else f'OT{ot_num}'
        periods.append({'label': label, 'away': _val(away_ls, i), 'home': _val(home_ls, i)})
    return periods

# Below this many current-season games played, a team's win%/split/ppg
# factors are blended with its final prior-season numbers (backtested on
# 2023->2024 and 2024->2025 week 1-4: prior-season data picked the correct
# winner more often than the current no-data default of a flat 50/50 split,
# which otherwise makes 4 of the model's 5 factors compute to exactly 0 for
# every week-1 game). Weight ramps linearly to 100% current-season data by
# the time a team has played this many games.
EARLY_SEASON_GAMES = 4


# Set True (via app.py's _cache_only() context manager) to make _cached_get
# serve whatever's already cached, however stale, instead of ever blocking on
# a live fetch — used by the Tonight hub, which just needs a fast best-effort
# summary and shouldn't pay the cost of this module's full live pipeline
# (scoreboard + per-game weather/injury summary prefetch across every game).
_CACHE_ONLY = False


def _cached_get(url, params, key, ttl):
    now = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if _CACHE_ONLY or now - ts < ttl:
            return data
    if _CACHE_ONLY:
        return None
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = odds_api.stamp_fetched(r.json(), now)
    except Exception:
        return _cache[key][0] if key in _cache else None
    _cache[key] = (data, now)
    return data


def _cached_compute(key, ttl, compute_fn):
    """TTL memoization for pure-Python/DB-backed computations, as opposed to
    _cached_get's HTTP fetches — shares the same _cache dict/namespace.
    Used around the offense/defense grade pipeline (a DB query plus
    aggregation per team, run twice per game — once per build_schedule_
    context/build_week_schedule_context call) so repeat requests (the
    Tonight hub's per-sport fetch, back-to-back page loads, etc.) don't
    redo it from scratch. A few minutes of staleness is fine: the
    underlying box scores only change when a game finishes, at most a
    handful of times a day."""
    now = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if now - ts < ttl:
            return data
    data = compute_fn()
    _cache[key] = (data, now)
    return data


def _parse_record(records, name):
    for rec in records:
        if rec.get('name', '').lower() == name.lower():
            return rec.get('summary', '0-0')
    return '—'


def _record_to_wl(summary):
    """'6-1' → (6, 1)"""
    try:
        parts = summary.split('-')
        return int(parts[0]), int(parts[1])
    except Exception:
        return 0, 0


def _get_nfl_season():
    """NFL season year currently in progress or most recently completed."""
    today = datetime.now(_ET).date()
    return today.year if today.month >= 9 else today.year - 1


# ── Season game log ────────────────────────────────────────────────────────────

def _get_season_game_log(season):
    """
    Returns list of {game_date, home_name, away_name, home_score, away_score,
    home_won} for every completed NFL regular-season game in `season`.

    Reads the local stats warehouse first (nfl_stats_db.get_season_game_log_db,
    same TeamGameStat table/approach nba_api.py's own _get_season_game_log
    now uses — see that module's comment for the full reasoning) and only
    falls back to the live 18-week ESPN scoreboard walk below when the DB
    has nothing for this season yet.
    """
    try:
        db_games = nfl_stats_db.get_season_game_log_db(season)
        if db_games:
            return db_games
    except Exception:
        pass

    key = f'nfl_season_log_{season}'
    now_ts = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if now_ts - ts < _TTL['season_log']:
            return data

    # A completed season never changes — see season_log_store.py. This is
    # the path last season's log takes for the early-season blend unless
    # it was backfilled into the DB.
    completed = season < _get_nfl_season()
    stored = season_log_store.load('nfl', season) if completed else None
    if stored is not None:
        _cache[key] = (stored, now_ts)
        return stored

    def _fetch_week(week):
        return _cached_get(
            ESPN_NFL,
            # `dates` (not `season`) is what actually selects the year on
            # this endpoint — see nfl_bootstrap.py's fetch_season_games for
            # the full explanation. Harmless here today since `season` is
            # always the current season anyway, but left implicit it would
            # silently break the moment this ever fetches a past season.
            {'seasontype': 2, 'week': week, 'season': season, 'dates': season, 'limit': 20},
            f'nfl_week_{season}_{week}',
            _TTL['season_log'],
        )

    # All 18 weeks in parallel (one at a time they were ~0.5s each), then
    # walked in order with the same early stop as before.
    with ThreadPoolExecutor(max_workers=8) as pool:
        weekly = list(pool.map(_fetch_week, range(1, 19)))

    games = []
    for week, week_data in enumerate(weekly, start=1):
        if not week_data:
            continue
        found_completed = False
        for event in week_data.get('events', []):
            comp  = event.get('competitions', [{}])[0]
            state = comp.get('status', {}).get('type', {}).get('state', 'pre')
            if state != 'post':
                continue
            tmap   = {c['homeAway']: c for c in comp.get('competitors', [])}
            home_c = tmap.get('home', {})
            away_c = tmap.get('away', {})
            try:
                h_score = int(home_c.get('score', 0) or 0)
                a_score = int(away_c.get('score', 0) or 0)
                h_name  = home_c.get('team', {}).get('displayName', '')
                a_name  = away_c.get('team', {}).get('displayName', '')
                if not h_name or not a_name:
                    continue
                games.append({
                    'game_date':  event.get('date', '')[:10],
                    'home_name':  h_name,
                    'away_name':  a_name,
                    'home_score': h_score,
                    'away_score': a_score,
                    'home_won':   h_score > a_score,
                })
                found_completed = True
            except Exception:
                pass
        # Stop early if a week returned no completed games and we're past week 3
        # (season not started yet, or season has ended and weeks are empty)
        if not found_completed and week > 3:
            break

    _cache[key] = (games, now_ts)
    if completed and games and all(weekly):
        season_log_store.save('nfl', season, games)
    return games


def _compute_team_season_stats(games):
    """Compute {team_name: {ppg, ppg_allowed}} from season game scores."""
    pts = defaultdict(lambda: {'for': 0, 'against': 0, 'g': 0})
    for g in games:
        pts[g['home_name']]['for']     += g['home_score']
        pts[g['home_name']]['against'] += g['away_score']
        pts[g['home_name']]['g']       += 1
        pts[g['away_name']]['for']     += g['away_score']
        pts[g['away_name']]['against'] += g['home_score']
        pts[g['away_name']]['g']       += 1
    return {
        t: {
            'ppg':         round(v['for']     / v['g'], 1),
            'ppg_allowed': round(v['against'] / v['g'], 1),
        }
        for t, v in pts.items() if v['g'] > 0
    }


def _get_prior_season_team_stats(season):
    """Final wins/losses, home/road split, and ppg/ppg_allowed for every team
    from `season` (the season *before* the one currently in progress). Used
    to blend in prior-season signal for early-current-season games — see
    EARLY_SEASON_GAMES."""
    key = f'nfl_prior_stats_{season}'
    now_ts = time.time()
    if key in _cache:
        data, ts = _cache[key]
        if now_ts - ts < _TTL['prior_season_stats']:
            return data

    games = _get_season_game_log(season)
    wl = defaultdict(lambda: {'wins': 0, 'losses': 0, 'split_w': 0, 'split_l': 0})
    for g in games:
        h, a, h_won = g['home_name'], g['away_name'], g['home_won']
        wl[h]['wins']    += 1 if h_won else 0
        wl[h]['losses']  += 0 if h_won else 1
        wl[h]['split_w'] += 1 if h_won else 0
        wl[h]['split_l'] += 0 if h_won else 1
        wl[a]['wins']    += 0 if h_won else 1
        wl[a]['losses']  += 1 if h_won else 0
        wl[a]['split_w'] += 0 if h_won else 1
        wl[a]['split_l'] += 1 if h_won else 0

    ppg = _compute_team_season_stats(games)
    result = {
        t: {**v, 'ppg': ppg.get(t, {}).get('ppg'), 'ppg_allowed': ppg.get(t, {}).get('ppg_allowed')}
        for t, v in wl.items()
    }
    _cache[key] = (result, now_ts)
    return result


def _apply_prior_season_blend(team, prior_stats):
    """When `team` has played fewer than EARLY_SEASON_GAMES games this
    season, blend its current-season win%/split%/ppg/ppg_allowed with last
    season's final numbers, weighted toward current-season data as more of
    it accumulates. Sets 'blend_*' keys consumed by nfl_model.predict();
    leaves the raw wins/losses/ppg fields untouched so the game card still
    displays the team's actual current-season record."""
    cur_games = team.get('wins', 0) + team.get('losses', 0)
    if cur_games >= EARLY_SEASON_GAMES:
        return
    prior = prior_stats.get(team.get('name', ''))
    if not prior:
        return

    w = cur_games / EARLY_SEASON_GAMES  # weight given to current-season data

    cur_win_pct = team['wins'] / cur_games if cur_games else 0.5
    prior_total = prior['wins'] + prior['losses']
    prior_win_pct = prior['wins'] / prior_total if prior_total else 0.5
    team['blend_win_pct'] = w * cur_win_pct + (1 - w) * prior_win_pct

    cur_split_total = team.get('split_w', 0) + team.get('split_l', 0)
    cur_split_pct = team['split_w'] / cur_split_total if cur_split_total else 0.5
    prior_split_total = prior['split_w'] + prior['split_l']
    prior_split_pct = prior['split_w'] / prior_split_total if prior_split_total else 0.5
    team['blend_split_pct'] = w * cur_split_pct + (1 - w) * prior_split_pct

    cur_ppg = team.get('ppg')
    if prior.get('ppg') is not None:
        team['blend_ppg'] = w * cur_ppg + (1 - w) * prior['ppg'] if cur_ppg is not None else prior['ppg']
    cur_ppga = team.get('ppg_allowed')
    if prior.get('ppg_allowed') is not None:
        team['blend_ppg_allowed'] = (
            w * cur_ppga + (1 - w) * prior['ppg_allowed'] if cur_ppga is not None else prior['ppg_allowed']
        )


def _team_recent_form(games, team_name, game_date, n=3):
    """Last n W/L results for team_name entering game_date, newest first."""
    tg = []
    for g in games:
        if g['game_date'] >= game_date:
            continue
        if g['home_name'] == team_name:
            tg.append((g['game_date'], 'W' if g['home_won'] else 'L'))
        elif g['away_name'] == team_name:
            tg.append((g['game_date'], 'W' if not g['home_won'] else 'L'))
    tg.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in tg[:n]]


def _team_rest_days(games, team_name, game_date):
    """Days between team_name's last completed game and game_date."""
    past = [g['game_date'] for g in games
            if (g['home_name'] == team_name or g['away_name'] == team_name)
            and g['game_date'] < game_date]
    if not past:
        return None
    try:
        last = datetime.strptime(max(past), '%Y-%m-%d').date()
        curr = datetime.strptime(game_date, '%Y-%m-%d').date()
        return (curr - last).days
    except Exception:
        return None


# ── Per-game detail: weather + injury report ─────────────────────────────────────
# Not present on the scoreboard payload — one extra cached request per game.

_INJURY_STATUS_ORDER = {'Out': 0, 'Doubtful': 1, 'Questionable': 2}


def _get_game_summary(event_id):
    if not event_id:
        return None
    return _cached_get(ESPN_NFL_SUMMARY, {'event': event_id}, f'nfl_summary_{event_id}', _TTL['summary'])


def _prefetch_game_summaries(events):
    """Warms _get_game_summary's cache for every event in parallel. ESPN's
    per-game summary endpoint (weather + injuries) has no batch form, and
    fetching a full week's 16 games one at a time was measured as the
    dominant cost of a cold page load (~3.3s of ~5.6s total) — each
    _build_game() call below hits this now-warm cache instead of making
    its own request."""
    event_ids = [e.get('id') for e in events if e.get('id')]
    if not event_ids:
        return
    with ThreadPoolExecutor(max_workers=min(len(event_ids), 8)) as pool:
        list(pool.map(_get_game_summary, event_ids))


def _parse_weather(summary):
    """None for domes/retractable roofs — ESPN omits the weather block entirely for those."""
    if not summary:
        return None
    wx = (summary.get('gameInfo') or {}).get('weather')
    if not wx or wx.get('temperature') is None:
        return None
    return {
        'temp':       wx.get('temperature'),
        'gust_mph':   wx.get('gust'),
        'precip_pct': wx.get('precipitation') or None,
    }


def _parse_injuries(summary):
    """{team_id: [{'id','name','pos','status'}, ...]}, current-week
    Out/Doubtful/Questionable only — long-term IR/PUP entries are
    already-known season-long absences, not this week's news. `id` is
    ESPN's own athlete id (confirmed present on every injury entry) — the
    same id PlayerGameStat.player_id uses, so this resolves directly
    against the local stats warehouse with no name-matching needed. See
    nfl_stats_db.ingest_injury_report(), which persists this same data
    (this function itself stays a pure parse — no DB write here)."""
    result = {}
    if not summary:
        return result
    for team_block in summary.get('injuries', []):
        team_id = (team_block.get('team') or {}).get('id')
        if not team_id:
            continue
        players = []
        for inj in team_block.get('injuries', []):
            status = inj.get('status', '')
            if status not in _INJURY_STATUS_ORDER:
                continue
            athlete = inj.get('athlete') or {}
            players.append({
                'id':     athlete.get('id', ''),
                'name':   athlete.get('displayName', ''),
                'pos':    (athlete.get('position') or {}).get('abbreviation', ''),
                'status': status,
            })
        players.sort(key=lambda p: _INJURY_STATUS_ORDER[p['status']])
        result[team_id] = players
    return result


# ── Per-game detail: team stats (live/final only) ───────────────────────────
# Same ESPN boxscore.teams[] schema cfb_api.py uses — see that module for the
# format notes. Rendered as the "Team Stats" panel in the details sheet,
# replacing the model factors panel while the game is live/final.
_TEAM_STAT_ORDER = [
    ('totalYards',          'Total Yards'),
    ('turnovers',           'Turnovers'),
    ('firstDowns',          '1st Downs'),
    ('totalPenaltiesYards', 'Penalties'),
    ('thirdDownEff',        '3rd Down'),
    ('fourthDownEff',       '4th Down'),
    ('possessionTime',      'Possession'),
]


def _stat_magnitude(val):
    """Reduce an ESPN stat's displayValue ('9-75', '2/8', '14:25', '98') to a
    single comparable number for sizing the away/home split bar."""
    if val is None:
        return 0.0
    s = str(val).strip()
    try:
        if '-' in s and s.count('-') == 1 and not s.startswith('-'):
            return float(s.split('-')[-1])
        if '/' in s:
            num, den = s.split('/')
            den = float(den)
            return (float(num) / den) if den else 0.0
        if ':' in s:
            m, sec = s.split(':')
            return float(m) * 60 + float(sec)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _parse_team_stats(summary, home_id, away_id):
    """Returns a list of {label, away, home, away_pct, home_pct} rows for the
    live/final team-stats panel, or None pre-kickoff / if ESPN hasn't
    populated the boxscore yet."""
    if not summary or not home_id or not away_id:
        return None
    teams = (summary.get('boxscore') or {}).get('teams') or []
    if len(teams) < 2:
        return None
    stat_maps = {}
    for t in teams:
        tid = str((t.get('team') or {}).get('id') or '')
        stat_maps[tid] = {s.get('name'): s.get('displayValue') for s in (t.get('statistics') or [])}
    home_stats = stat_maps.get(str(home_id))
    away_stats = stat_maps.get(str(away_id))
    if not home_stats or not away_stats:
        return None
    rows = []
    for key, label in _TEAM_STAT_ORDER:
        away_val = away_stats.get(key)
        home_val = home_stats.get(key)
        if away_val is None and home_val is None:
            continue
        a_mag = _stat_magnitude(away_val)
        h_mag = _stat_magnitude(home_val)
        total = a_mag + h_mag
        away_pct = (a_mag / total * 100) if total > 0 else 50.0
        home_pct = 100 - away_pct
        rows.append({
            'label': label, 'away': away_val, 'home': home_val,
            'away_pct': round(away_pct, 1), 'home_pct': round(home_pct, 1),
        })
    return rows or None


# ── Live scores ────────────────────────────────────────────────────────────────

def get_live_scores(date_str=None):
    """
    Returns {game_key: score_dict} for NFL games on `date_str` (YYYY-MM-DD ET,
    defaults to today) with a 2-min cache. Passing a past date lets an open bet
    from a prior day keep showing its final score until the bet is closed.
    """
    from odds_api import _normalize
    target_str = date_str or _today_et()
    params = {'dates': target_str.replace('-', '')} if date_str else {}
    data = _cached_get(ESPN_NFL, params, f'nfl_scores_{target_str}', 120)
    scores = {}
    if not data:
        return scores
    for event in data.get('events', []):
        if _event_date_et(event.get('date', '')) != target_str:
            continue
        comp      = event.get('competitions', [{}])[0]
        status_obj = comp.get('status', {}).get('type', {})
        state     = status_obj.get('state', 'pre')
        if state == 'in':
            status = 'Live'
        elif state == 'post':
            status = 'Final'
        else:
            status = 'Preview'
        teams = {}
        for competitor in comp.get('competitors', []):
            side   = competitor.get('homeAway', 'home')
            team   = competitor.get('team', {})
            teams[side] = {
                'name':  team.get('displayName', ''),
                'abbr':  team.get('abbreviation', ''),
                'score': competitor.get('score'),
            }
        home = teams.get('home', {})
        away = teams.get('away', {})
        if not home or not away:
            continue
        gk = f"{_normalize(home['name'])}_{_normalize(away['name'])}"
        period = None
        if status == 'Live':
            period = status_obj.get('detail', '')
        elif status == 'Final':
            period = 'Final'
        scores[gk] = {
            'status':     status,
            'away_abbr':  away.get('abbr', ''),
            'home_abbr':  home.get('abbr', ''),
            'away_logo':  f"https://a.espncdn.com/i/teamlogos/nfl/500/{away.get('abbr', '').lower()}.png" if away.get('abbr') else '',
            'home_logo':  f"https://a.espncdn.com/i/teamlogos/nfl/500/{home.get('abbr', '').lower()}.png" if home.get('abbr') else '',
            'away_score': away.get('score'),
            'home_score': home.get('score'),
            'period':     period,
            'away_logo':  f"https://a.espncdn.com/i/teamlogos/nfl/500/{away.get('abbr', '').lower()}.png" if away.get('abbr') else None,
            'home_logo':  f"https://a.espncdn.com/i/teamlogos/nfl/500/{home.get('abbr', '').lower()}.png" if home.get('abbr') else None,
        }
    return scores


def get_live_game_states(date_str=None):
    """
    Returns {game_key: state_dict} for NFL games on `date_str` (defaults to
    today, ET) — status, score, and quarter/clock/down-distance live_state,
    matching the shape templates/_nfl_game_card.html renders server-side.
    Reuses get_live_scores()'s 2-min cache (same underlying ESPN call) so
    polling the /nfl schedule page adds no extra API traffic beyond what the
    open-bets widget already costs.
    """
    from odds_api import _normalize
    target_str = date_str or _today_et()
    params = {'dates': target_str.replace('-', '')} if date_str else {}
    data = _cached_get(ESPN_NFL, params, f'nfl_scores_{target_str}', 120)
    states = {}
    if not data:
        return states
    for event in data.get('events', []):
        if _event_date_et(event.get('date', '')) != target_str:
            continue
        comp       = event.get('competitions', [{}])[0]
        status_obj = comp.get('status', {}).get('type', {})
        state      = status_obj.get('state', 'pre')
        if state == 'in':
            status = 'Live'
        elif state == 'post':
            status = 'Final'
        else:
            status = 'Preview'
        teams = {}
        for competitor in comp.get('competitors', []):
            side = competitor.get('homeAway', 'home')
            team = competitor.get('team', {})
            teams[side] = {
                'id':    team.get('id'),
                'name':  team.get('displayName', ''),
                'score': competitor.get('score'),
            }
        home = teams.get('home', {})
        away = teams.get('away', {})
        if not home or not away:
            continue
        gk = f"{_normalize(home['name'])}_{_normalize(away['name'])}"

        live_state = None
        if state == 'in':
            live_status = comp.get('status', {}) or {}
            situation   = comp.get('situation', {}) or {}
            poss_id     = situation.get('possession')
            live_state = {
                'period':          live_status.get('period'),
                'display_clock':   live_status.get('displayClock'),
                'clock_text':      status_obj.get('shortDetail') or status_obj.get('detail'),
                'down_distance':   situation.get('shortDownDistanceText') or situation.get('downDistanceText'),
                'field_pos':       situation.get('possessionText'),
                'is_redzone':      bool(situation.get('isRedZone')),
                'home_timeouts':   situation.get('homeTimeouts'),
                'away_timeouts':   situation.get('awayTimeouts'),
                'possession_home': bool(poss_id) and poss_id == home.get('id'),
                'possession_away': bool(poss_id) and poss_id == away.get('id'),
            }

        states[gk] = {
            'status':      status,
            'away_score':  away.get('score'),
            'home_score':  home.get('score'),
            'live_state':  live_state,
        }
    return states


# ── Schedule context ───────────────────────────────────────────────────────────

def _build_game(event, team_stats, game_log, nfl_odds_map, prior_stats=None):
    """Builds one game's full display dict — teams, live state, model, odds,
    weather, injuries. Shared by build_schedule_context() (the daily-digest
    cache warmer) and build_week_schedule_context() (the /nfl page) so both
    render identically off templates/_nfl_game_card.html."""
    from odds_api import _normalize

    comp = event.get('competitions', [{}])[0]
    venue_obj = comp.get('venue', {})
    venue = venue_obj.get('fullName', '')
    if venue_obj.get('city'):
        venue += f", {venue_obj['city']}"

    status_obj = comp.get('status', {}).get('type', {})
    state = status_obj.get('state', 'pre')
    if state == 'in':
        status = 'Live'
    elif state == 'post':
        status = 'Final'
    else:
        status = 'Preview'

    teams = {}
    for competitor in comp.get('competitors', []):
        side = competitor.get('homeAway', 'home')
        team = competitor.get('team', {})
        records = competitor.get('records', [])
        overall = _parse_record(records, 'overall')
        home_r  = _parse_record(records, 'Home')
        away_r  = _parse_record(records, 'Road')
        w, l = _record_to_wl(overall)

        if side == 'home':
            split_summary = home_r
            split_label   = 'Home'
        else:
            split_summary = away_r
            split_label   = 'Away'

        split_w, split_l = _record_to_wl(split_summary)

        abbrev = team.get('abbreviation', '')
        teams[side] = {
            'id':          team.get('id'),   # ESPN team id — needed to match situation.possession below
            'name':        team.get('displayName', ''),
            'abbrev':      abbrev,
            'abbr':        abbrev,   # alias used in model template
            'logo_url':    f"https://a.espncdn.com/i/teamlogos/nfl/500/{abbrev.lower()}.png",
            'wins':        w,
            'losses':      l,
            'ot_losses':   None,
            'split_w':     split_w,
            'split_l':     split_l,
            'split_label': split_label,
            'side':        side,
            'form':        [],
            'score':       competitor.get('score'),
            'ppg':         None,
            'ppg_allowed': None,
            'rest_days':   None,
            'injuries':    [],
        }

    away = teams.get('away', {})
    home = teams.get('home', {})

    summary    = _get_game_summary(event.get('id'))
    weather    = _parse_weather(summary)
    injury_map = _parse_injuries(summary)
    home['injuries'] = injury_map.get(home.get('id'), [])
    away['injuries'] = injury_map.get(away.get('id'), [])

    # Persist today's injury report into the local warehouse (app.py's
    # InjuryStatus) — see that model's docstring for why: this is new data
    # this app never kept before (the live fetch above was always thrown
    # away after rendering). DB-checked first so a page re-render within
    # the same ET day doesn't re-write identical rows every time; only
    # ingests when today's date has nothing stored yet for that team.
    _today_str = _today_et()
    for side_team in (home, away):
        tid = side_team.get('id')
        if not tid:
            continue
        try:
            if not nfl_stats_db.has_injury_snapshot(tid, _today_str):
                nfl_stats_db.ingest_injury_report(tid, injury_map.get(tid, []), _today_str)
        except Exception:
            pass

    # ── Live game state — quarter, clock, down/distance, possession,
    # field position, red zone, timeouts. ESPN's `situation` object is
    # only present while state == 'in'; it goes away between plays'
    # snapshots occasionally (e.g. right at a quarter change), so every
    # field here is optional and the template only shows what's
    # present. Field names below are ESPN's standard (undocumented but
    # widely-used) football scoreboard schema — not yet verified
    # against a real live NFL game since this was built in the
    # off-season; if anything renders oddly once week 1 kicks off,
    # check the actual payload shape first before assuming the model
    # or template is wrong.
    live_state = None
    if state == 'in':
        live_status = comp.get('status', {}) or {}
        situation   = comp.get('situation', {}) or {}
        poss_id     = situation.get('possession')
        live_state = {
            'period':        live_status.get('period'),
            'display_clock': live_status.get('displayClock'),
            'clock_text':    status_obj.get('shortDetail') or status_obj.get('detail'),
            'down_distance': situation.get('shortDownDistanceText') or situation.get('downDistanceText'),
            'field_pos':     situation.get('possessionText'),
            'is_redzone':    bool(situation.get('isRedZone')),
            'home_timeouts': situation.get('homeTimeouts'),
            'away_timeouts': situation.get('awayTimeouts'),
            'possession_home': bool(poss_id) and poss_id == home.get('id'),
            'possession_away': bool(poss_id) and poss_id == away.get('id'),
        }

    # Enrich with season stats, recent form, and rest days entering *this*
    # game's date — not "today", since a week view renders games that
    # haven't happened yet (or already have, for past weeks).
    game_date_et = _event_date_et(event.get('date', ''))
    for team in (home, away):
        name = team.get('name', '')
        ts   = team_stats.get(name, {})
        team['ppg']         = ts.get('ppg')
        team['ppg_allowed'] = ts.get('ppg_allowed')
        team['form']        = _team_recent_form(game_log, name, game_date_et)
        team['rest_days']   = _team_rest_days(game_log, name, game_date_et)
        if prior_stats:
            _apply_prior_season_blend(team, prior_stats)

    game_odds = odds_api.lookup_game_odds(nfl_odds_map, home.get('name', ''), away.get('name', ''),
                                           game_date=event.get('date', '')[:13] or None)

    # Run the model
    market_home_prob = game_odds.get('home_implied') if game_odds else None
    try:
        model = nfl_model.predict(home, away, game_time_utc=event.get('date', ''),
                                   market_home_prob=market_home_prob)
        model['factors'].sort(key=lambda f: abs(f[1]), reverse=True)
    except Exception:
        model = None

    # Blend in the offense/defense unit-grade signal (nfl_player_model.py)
    # via the fitted weights in nfl_ensemble_model.py — see
    # nfl_ensemble_bootstrap.py for the backtest behind this. Wrapped in
    # its own try/except, independent of the team model above — a
    # warehouse read returning too little history should degrade to the
    # team-only model, never break the page. Probability-only (no spread
    # blend) — see nfl_player_model.predict()'s docstring for why.
    if model is not None:
        try:
            team_prob = model['home_prob']

            def _grades(team_id):
                # Offense: injury-aware — excludes any CONFIRMED-OUT key
                # player's own contribution from each game in the lookback
                # window before grading (see nfl_player_model.compute_
                # offense_grade_excluding()'s module comment for why: a
                # blind recent-games aggregate can't otherwise tell the
                # difference between "this team's starting QB played
                # great" and "this team's offense is great," which matters
                # the moment that QB is the one who's actually OUT tonight).
                # Defense stays on the plain team aggregate — no reliable
                # per-player "key defender" identification exists yet from
                # this box score source (sparse D-stat categories, no
                # position labels — see identify_key_players()'s docstring).
                def _compute():
                    games_with_players = nfl_stats_db.get_team_games_with_players_db(
                        team_id, before_date=game_date_et)
                    # "As of today" (not game_date_et, which can be days in
                    # the future) — ESPN's injury report is current-state,
                    # so the latest snapshot we have IS the best available
                    # read for any upcoming game, not just one dated on the
                    # game's own day.
                    unavailable_ids = nfl_stats_db.get_unavailable_player_ids(team_id, _today_str)
                    offense = (nfl_player_model.compute_offense_grade_excluding(games_with_players, unavailable_ids)
                               if games_with_players else None)

                    _, def_list = nfl_stats_db.get_team_game_aggregates_db(team_id, before_date=game_date_et)
                    defense = nfl_player_model.compute_defense_grade(def_list)
                    return offense, defense
                return _cached_compute(f'nfl_grades_{team_id}_{game_date_et}_{_today_str}',
                                        _TTL['player_grades'], _compute)

            home_off, home_def = _grades(home.get('id'))
            away_off, away_def = _grades(away.get('id'))
            player_pred = nfl_player_model.predict(home_off, home_def, away_off, away_def)

            ensemble = (nfl_ensemble_model.predict(team_prob, player_pred['home_prob'])
                        if player_pred else None)

            model['team_only_prob'] = team_prob
            model['player_prob']    = player_pred['home_prob'] if player_pred else None
            model['blended']        = ensemble is not None
            if ensemble:
                model['home_prob'] = ensemble['home_prob']
                model['away_prob'] = round(1.0 - ensemble['home_prob'], 4)
        except Exception:
            model['blended'] = False

    # Publish DraftKings' number nudged by the model, not the model alone:
    # see market_anchor.py for the diagnosis behind it. raw_prob keeps the
    # model's own opinion for grading and for refitting the weight.
    if model is not None and market_home_prob is not None:
        w = market_anchor.load_weight('NFL')
        model['raw_prob'] = model['home_prob']
        model['anchor_weight'] = w
        model['home_prob'] = round(market_anchor.anchor(model['raw_prob'], market_home_prob, w), 4)
        model['away_prob'] = round(1.0 - model['home_prob'], 4)

    espn_odds  = (comp.get('odds') or [{}])[0]
    odds_line  = espn_odds.get('details', '')
    over_under = espn_odds.get('overUnder')
    # ESPN's spread/total move in-play too — hold the last pre-game line once live.
    _espn_key = str(event.get('id') or '')
    if _espn_key:
        if status == 'Preview':
            if odds_line or over_under is not None:
                odds_history.save_pregame('nfl_espn', _espn_key,
                                          {'odds_line': odds_line, 'over_under': over_under})
        else:
            _frozen = odds_history.get_pregame('nfl_espn', _espn_key)
            if _frozen:
                odds_line, over_under = _frozen['odds_line'], _frozen['over_under']

    a_ab = away.get('abbrev', '')
    h_ab = home.get('abbrev', '')

    team_stats = _parse_team_stats(summary, home.get('id'), away.get('id')) if status in ('Live', 'Final') else None

    # Persist a Final game's result into the local stats warehouse
    # (nfl_stats_db.py) — no extra API call needed, the scoreboard event
    # already has both teams' final scores. Idempotent (upsert), so this
    # runs fine on every _build_game() call for a Final game, not just the
    # first time it goes Final. Future reads (nfl_api._get_season_game_log)
    # use this table instead of re-walking 18 weeks of ESPN scoreboard.
    if status == 'Final':
        try:
            home_score = float(home['score']) if home.get('score') is not None else None
            away_score = float(away['score']) if away.get('score') is not None else None
            game_type = nfl_stats_db.GAME_TYPE_BY_ESPN_SEASON_TYPE.get(
                event.get('season', {}).get('type'), 'regular')
            nfl_stats_db.ingest_team_game(
                event.get('id'), game_date_et, _get_nfl_season(), game_type,
                home.get('id'), away.get('id'), home.get('name'), away.get('name'),
                home_score, away_score)

            # Player-level box score — reuses `summary` (already fetched
            # above for weather/injuries), so this is zero extra API calls.
            # See nfl_boxscore_api.py's module docstring for why football's
            # box score is stored as JSON per player instead of NBA's flat
            # stat columns.
            player_boxscore = nfl_boxscore_api.parse_player_boxscore(summary)
            if player_boxscore:
                # Skipped when nothing changed since the last ingest — see
                # nfl_stats_db.box_score_fingerprint; this block was most
                # of every warm /nfl render's time.
                fingerprint = nfl_stats_db.box_score_fingerprint(
                    game_date_et, _get_nfl_season(), game_type, home.get('id'), away.get('id'),
                    player_boxscore, nfl_playbyplay_api.parse_play_splits(summary))
                if not nfl_stats_db.box_score_unchanged(event.get('id'), fingerprint):
                    nfl_stats_db.ingest_player_stats(
                        event.get('id'), game_date_et, _get_nfl_season(), game_type,
                        home.get('id'), away.get('id'), player_boxscore)
                    nfl_stats_db.ingest_team_defense_vs_position(
                        event.get('id'), home.get('id'), away.get('id'), player_boxscore)
                    nfl_stats_db.ingest_play_by_play(
                        event.get('id'), game_date_et, _get_nfl_season(), game_type, summary)
                    nfl_stats_db.mark_box_score_ingested(event.get('id'), fingerprint)

            # Weather — best-effort, going forward only (see TeamGameStat.
            # weather_temp's docstring in app.py: ESPN drops this off
            # completed games, so this only ever lands when _build_game()
            # runs for a game that's STILL in ESPN's near-term window).
            nfl_stats_db.ingest_weather(event.get('id'), weather)
        except Exception:
            pass

    # Game-total (O/U) projection — tracking only, never a ★ pick (totals
    # were dropped from the UI 2026-10-23 for having no edge; restored
    # 2026-11-05 purely so the paper ledger grades them). See
    # football_total_model.py. Blended PPG the same way the win model uses it.
    home_ppg         = home.get('blend_ppg', home.get('ppg'))
    home_ppg_allowed = home.get('blend_ppg_allowed', home.get('ppg_allowed'))
    away_ppg         = away.get('blend_ppg', away.get('ppg'))
    away_ppg_allowed = away.get('blend_ppg_allowed', away.get('ppg_allowed'))
    total_inputs = {
        'home_id': home.get('id'), 'home_ppg': home_ppg, 'home_ppg_allowed': home_ppg_allowed,
        'away_id': away.get('id'), 'away_ppg': away_ppg, 'away_ppg_allowed': away_ppg_allowed,
    }
    try:
        total_model = football_total_model.predict_total(
            'NFL', home.get('id'), home_ppg, home_ppg_allowed,
            away.get('id'), away_ppg, away_ppg_allowed, allow_fetch=not _CACHE_ONLY)
    except Exception:
        total_model = None

    return {
        'game_id':       event.get('id'),
        'game_time_utc': event.get('date', ''),
        'status':        status,
        'venue':         venue,
        'away':          away,
        'home':          home,
        'odds_line':     odds_line,
        'over_under':    over_under,
        'sport':         'NFL',
        'odds':          game_odds,
        'model':         model,
        'total_model':   total_model,
        'total_inputs':  total_inputs,
        'weather':       weather,
        'team_stats':    team_stats,
        'bet_name':      f"{a_ab} @ {h_ab}",
        'game_key':      f"{_normalize(home['name'])}_{_normalize(away['name'])}",
        'live_state':    live_state,
        'linescore':     _parse_linescores(comp) if status != 'Preview' else None,
        # ESPN season.type: 1=preseason, 2=regular, 3=postseason. Still
        # shown live (useful to see today's score even in August), but
        # _upsert_predictions uses this to skip writing preseason games
        # into game_predictions — backup-heavy, min-effort preseason
        # results would otherwise corrupt the Model Performance page's
        # regular-season accuracy/calibration tracking.
        'is_preseason':  event.get('season', {}).get('type') == 1,
    }


def get_today_game_count():
    """Cheap today's-game count for the sport-chip badge — shares the same
    cached scoreboard fetch/cache key as build_schedule_context() without
    paying for any of its team-stats/odds/model enrichment."""
    today_str = _today_et()
    data = _cached_get(ESPN_NFL, {}, f'nfl_{today_str}', _TTL['scoreboard'])
    if not data:
        return 0
    events = data.get('events', [])
    return len([e for e in events if _event_date_et(e.get('date', '')) == today_str])


def get_season_phase():
    """Current NFL season phase ('preseason'/'regular'/'postseason'), or
    None on fetch failure/unknown. Reuses the same cached scoreboard fetch
    as get_today_game_count() (same cache key) — no extra request in the
    common case. ESPN's leagues[0].season.type: 1=preseason, 2=regular,
    3=postseason."""
    today_str = _today_et()
    data = _cached_get(ESPN_NFL, {}, f'nfl_{today_str}', _TTL['scoreboard'])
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


def build_schedule_context():
    """Returns today's NFL games from ESPN with model predictions. Empty list during offseason."""
    today_str = _today_et()
    data = _cached_get(ESPN_NFL, {}, f'nfl_{today_str}', _TTL['scoreboard'])
    if not data:
        return []

    events = data.get('events', [])
    today_events = [
        e for e in events
        if _event_date_et(e.get('date', '')) == today_str
    ]
    if not today_events:
        return []

    season       = _get_nfl_season()
    game_log     = _get_season_game_log(season)
    team_stats   = _compute_team_season_stats(game_log)
    prior_stats  = _get_prior_season_team_stats(season - 1)
    nfl_odds_map = odds_api.get_odds_map('nfl', events=today_events)

    _prefetch_game_summaries(today_events)
    football_total_model.prefetch_pace('NFL', today_events, allow_fetch=not _CACHE_ONLY)
    games = [_build_game(event, team_stats, game_log, nfl_odds_map, prior_stats) for event in today_events]

    date_display = _fmt(datetime.now(_ET), '%a, %b %-d')

    return [{'date': today_str, 'date_display': date_display, 'games': games}]


# ── Week schedule context ─────────────────────────────────────────────────────

_REG_SEASON_WEEKS = 18


def get_current_week():
    """(season, week_number) for the week containing "now".

    ESPN's no-param scoreboard endpoint returns a 'week.number' field that's
    meant to track the current week, but it doesn't reliably auto-advance —
    it can stay pinned to the prior week for days after that week's games
    have finished. Pulling the regular-season week date ranges from the
    scoreboard's 'calendar' block fixes most of that lag, but the calendar's
    week boundary is a fixed Tue/Wed cutover — it stays "current" for hours
    after every game in the week has already gone Final (e.g. all day
    Tuesday, following Monday Night Football). So on top of the date-range
    pick, check whether every game in that week is already Final; if so,
    advance to the next week early rather than waiting for the calendar
    cutover.
    """
    season = _get_nfl_season()
    data = _cached_get(
        ESPN_NFL,
        {'seasontype': 2, 'week': 1, 'year': season},
        f'nfl_calendar_{season}',
        _TTL['season_log'],
    )
    now = datetime.now(timezone.utc)
    leagues = (data or {}).get('leagues') or [{}]
    calendar = leagues[0].get('calendar') or []
    reg_season = next((c for c in calendar if c.get('value') == '2'), None)
    entries = reg_season.get('entries', []) if reg_season else []

    week = 1
    for entry in entries:
        try:
            start = datetime.fromisoformat(entry['startDate'].replace('Z', '+00:00'))
            end = datetime.fromisoformat(entry['endDate'].replace('Z', '+00:00'))
        except (KeyError, ValueError):
            continue
        if start <= now <= end:
            week = int(entry['value'])
            break
        if now > end:
            week = int(entry['value'])  # last completed week; overwritten by later entries

    if week < _REG_SEASON_WEEKS and _week_is_complete(season, week):
        week += 1

    return season, week


def _week_is_complete(season, week):
    """True if every scheduled game in this regular-season week has gone Final.
    Used to advance the "current week" pointer as soon as the week's last game
    ends, instead of waiting for the calendar's fixed Tue/Wed cutover."""
    data = _cached_get(
        ESPN_NFL,
        {'seasontype': 2, 'week': week, 'year': season},
        f'nfl_week_complete_{season}_{week}',
        _TTL['scoreboard'],
    )
    events = (data or {}).get('events', [])
    if not events:
        return False
    return all(
        e.get('competitions', [{}])[0].get('status', {}).get('type', {}).get('state') == 'post'
        for e in events
    )


def build_week_schedule_context(week=None):
    """Returns a full NFL week's games grouped by day — same shape as
    build_schedule_context() (a list of {date, date_display, games}) under
    'days', so the game-card rendering is identical to the daily view.
    `week=None` uses the current week. Clamped to the 18-week regular season."""
    season, current_week = get_current_week()
    if week is None:
        week = current_week
    week = max(1, min(_REG_SEASON_WEEKS, week))

    data = _cached_get(
        ESPN_NFL,
        # Regular season only (seasontype=2) — matches _get_season_game_log's
        # convention; a "week" concept doesn't apply the same way to preseason.
        {'seasontype': 2, 'week': week, 'season': season, 'dates': season, 'limit': 20},
        f'nfl_week_sched_{season}_{week}',
        _TTL['scoreboard'],
    )
    events = (data or {}).get('events', [])

    game_log     = _get_season_game_log(season)
    team_stats   = _compute_team_season_stats(game_log)
    prior_stats  = _get_prior_season_team_stats(season - 1)
    nfl_odds_map = odds_api.get_odds_map('nfl', events=events)

    _prefetch_game_summaries(events)
    football_total_model.prefetch_pace('NFL', events, allow_fetch=not _CACHE_ONLY)
    by_date = defaultdict(list)
    for event in events:
        by_date[_event_date_et(event.get('date', ''))].append(
            _build_game(event, team_stats, game_log, nfl_odds_map, prior_stats)
        )

    today_str = _today_et()
    days = []
    for d in sorted(by_date.keys()):
        date_display = _fmt(datetime.strptime(d, '%Y-%m-%d'), '%a, %b %-d')
        days.append({'date': d, 'date_display': date_display, 'games': by_date[d], 'is_today': d == today_str})

    return {
        'week':            week,
        'season':          season,
        'is_current_week': week == current_week,
        'prev_week':       week - 1 if week > 1 else None,
        'next_week':       week + 1 if week < _REG_SEASON_WEEKS else None,
        'days':            days,
    }


def build_week_games_light(week=None, season=None):
    """Minimal version of build_week_schedule_context() for callers that only
    need game_id/home/away/kickoff time — no model, no odds, no weather/
    injuries, no DB ensemble-blend queries. Used by /nfl/lineup, which never
    renders any of the heavier output: its template only ever reads
    g.game_id/g.home/g.away/g.game_time_utc/g.status off each game dict, so
    building the full _build_game() result for every game in the week (the
    dominant cost of a cold /nfl page load — see build_week_schedule_context's
    per-game weather/injury prefetch and ensemble-blend DB queries) is pure
    waste here. Shares the same scoreboard cache key/TTL as the full
    function, so this never duplicates the ESPN fetch build_week_schedule_
    context (or the background warmer) already did for the same week.

    `season` (optional): overrides get_current_week()'s own season pick —
    every other caller wants "whatever season is live right now," but a
    historical backtest (e.g. nfl_game_simulator.simulate_week() walking a
    past season for validation) needs a specific past season's scoreboard,
    not the current one. ESPN's scoreboard endpoint serves old seasons the
    same way it serves the current one, so this is just a parameter
    passthrough — no new fetch path. `is_current_week` in the return value
    is still computed against the REAL current week (not meaningful for a
    past-season call — the caller already knows it asked for history)."""
    current_season, current_week = get_current_week()
    season = season or current_season
    if week is None:
        week = current_week
    week = max(1, min(_REG_SEASON_WEEKS, week))

    data = _cached_get(
        ESPN_NFL,
        {'seasontype': 2, 'week': week, 'season': season, 'dates': season, 'limit': 20},
        f'nfl_week_sched_{season}_{week}',
        _TTL['scoreboard'],
    )
    events = (data or {}).get('events', [])

    games = []
    for event in events:
        comp = event.get('competitions', [{}])[0]
        state = comp.get('status', {}).get('type', {}).get('state', 'pre')
        status = 'Live' if state == 'in' else 'Final' if state == 'post' else 'Preview'

        teams = {}
        for competitor in comp.get('competitors', []):
            side = competitor.get('homeAway', 'home')
            team = competitor.get('team', {})
            abbrev = team.get('abbreviation', '')
            teams[side] = {
                'id':       team.get('id'),
                'name':     team.get('displayName', ''),
                'abbrev':   abbrev,
                'abbr':     abbrev,
                'logo_url': f"https://a.espncdn.com/i/teamlogos/nfl/500/{abbrev.lower()}.png",
            }

        games.append({
            'game_id':       event.get('id'),
            'game_time_utc': event.get('date', ''),
            'status':        status,
            'home':          teams.get('home', {}),
            'away':          teams.get('away', {}),
        })

    games.sort(key=lambda g: g['game_time_utc'] or '')

    return {
        'week':            week,
        'season':          season,
        'is_current_week': week == current_week,
        'prev_week':       week - 1 if week > 1 else None,
        'next_week':       week + 1 if week < _REG_SEASON_WEEKS else None,
        'games':           games,
    }
