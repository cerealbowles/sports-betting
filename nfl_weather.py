"""
nfl_weather.py — Kickoff forecast for an NFL game, and what it's worth in
fantasy points.

Source: Open-Meteo's free hourly forecast (no key, ~16 days out) at the home
team's stadium (team_venues.NFL_TEAMS). Domes and usually-closed roofs get
no forecast. Neutral-site/international games are read at the home team's
own stadium, which is wrong for those few games.

What the 2026-12-16 backtest found (full PPR, outdoor games, residual =
actual minus ESPN's own weekly projection, weeks 1-14 2026, game-clustered
bootstrap; replicated against our projection on 2024-25):
  - Rain at kickoff (>= 0.05 in over the first 4 hours): about -1.6 pts per
    skill player vs ESPN (27 games, CI -2.5 to -0.7), -1.1 on 2024-25 (15
    games, CI crosses 0). ESPN doesn't price it.
  - Wind on its own (dry, top-20% wind), cold, domes and the opposing
    defense's record vs the position: nothing beyond ESPN's projection.
  - Kickers and D/ST: nothing reliable yet (D/ST leans up in rain).
So rain is the one factor shown with a point value, and only as context
and a tiebreak for coin-flip calls — it never moves ESPN's projection (same
"thin-sample signals don't move picks" rule as the betting side).
"""
from datetime import datetime, timedelta, timezone

import requests

import shared_cache
import team_venues

FORECAST_URL = 'https://api.open-meteo.com/v1/forecast'
CACHE_TTL = 3600
WINDOW_HOURS = 4           # a game's weather = kickoff hour + the next 3
RAIN_IN = 0.05             # backtest's rain line, inches over the window
RAIN_EFFECT_PTS = -1.3     # pooled 2026 (-1.6) and 2024-25 (-1.1), skill positions
SKILL = ('QB', 'RB', 'WR', 'TE')
RAIN_SHOWN_AT = 0.3       # below this a forecast's rain chance is noise, not a call
WINDY_MPH = 15             # shown as context only (no measured effect)
COLD_F = 32


def is_dome(home_abbr):
    v = team_venues.NFL_TEAMS.get(home_abbr)
    return bool(v and v[4])


def _hourly(home_abbr):
    """Open-Meteo hourly forecast for one stadium, cached across workers."""
    key = f'nfl_wx_{home_abbr}'
    hit = shared_cache.get(key, CACHE_TTL)
    if hit is not None:
        return hit
    v = team_venues.NFL_TEAMS.get(home_abbr)
    if not v:
        return None
    try:
        r = requests.get(FORECAST_URL, timeout=8, params={
            'latitude': v[1], 'longitude': v[2], 'timezone': 'UTC', 'forecast_days': 16,
            'hourly': 'temperature_2m,precipitation,precipitation_probability,wind_speed_10m,wind_gusts_10m',
            'temperature_unit': 'fahrenheit', 'wind_speed_unit': 'mph', 'precipitation_unit': 'inch'})
        r.raise_for_status()
        hourly = r.json().get('hourly')
    except (requests.RequestException, ValueError) as e:
        print(f'[nfl-weather] forecast failed for {home_abbr}: {e}', flush=True)
        return None
    shared_cache.put(key, hourly)
    return hourly


def summarize(hourly, kickoff_utc):
    """Kickoff-window weather from an Open-Meteo hourly block, or None when
    the window is outside the forecast."""
    if not hourly or not hourly.get('time'):
        return None
    start = kickoff_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    want = {(start + timedelta(hours=i)).strftime('%Y-%m-%dT%H:00') for i in range(WINDOW_HOURS)}
    idx = [i for i, t in enumerate(hourly['time']) if t in want]
    if not idx:
        return None

    def vals(field):
        return [hourly[field][i] for i in idx if hourly.get(field) and hourly[field][i] is not None]

    temp, wind, gust = vals('temperature_2m'), vals('wind_speed_10m'), vals('wind_gusts_10m')
    precip, prob = vals('precipitation'), vals('precipitation_probability')
    if not temp:
        return None
    return {
        'temp': round(sum(temp) / len(temp)),
        'wind': round(sum(wind) / len(wind)) if wind else None,
        'gust': round(max(gust)) if gust else None,
        'precip_in': round(sum(precip), 2) if precip else 0.0,
        'precip_prob': max(prob) if prob else None,
    }


def rain_chance(wx):
    """0-1 chance the kickoff window is a 'rain game' by the backtest's line.
    The forecast amount alone misses scattered showers, so take the larger
    of the hourly probability and a full 'yes' when the forecast total
    already clears the line."""
    if not wx:
        return 0.0
    p = (wx.get('precip_prob') or 0) / 100.0
    return 1.0 if (wx.get('precip_in') or 0) >= RAIN_IN else p


def rain_points(position, wx):
    """Expected fantasy-point effect of rain for one player (negative), or
    0 for a dome, no forecast or a non-skill position."""
    chance = rain_chance(wx)
    if position not in SKILL or chance < RAIN_SHOWN_AT:
        return 0.0
    return round(RAIN_EFFECT_PTS * chance, 1)


def label(wx):
    """(short text, tone) for a chip, or None for unremarkable weather."""
    if not wx:
        return None
    chance = rain_chance(wx)
    snow = wx['temp'] <= COLD_F
    if chance >= 0.5:
        word = 'Snow' if snow else 'Rain'
        return (f"{word} likely" if chance < 1.0 else word), 'gold'
    if chance >= RAIN_SHOWN_AT:
        return f"{round(chance * 100)}% {'snow' if snow else 'rain'}", 'gold'
    if (wx.get('wind') or 0) >= WINDY_MPH:
        return f"Wind {wx['wind']} mph", 'navy'
    if wx['temp'] <= COLD_F:
        return f"{wx['temp']}°F", 'navy'
    return None


def describe(wx):
    """The kickoff forecast in one sentence for a player card."""
    if not wx:
        return None
    bits = [f"{wx['temp']}°F"]
    if wx.get('wind') is not None:
        bits.append(f"wind {wx['wind']} mph" + (f" (gusts {wx['gust']})" if wx.get('gust') and wx['gust'] >= wx['wind'] + 8 else ''))
    if wx.get('precip_prob') is not None:
        bits.append(f"{wx['precip_prob']}% chance of precipitation")
    return ', '.join(bits) + '.'


def game_weather(home_abbr, kickoff_utc, now=None):
    """{'dome': True} for a dome; the kickoff-window summary for an outdoor
    game inside the forecast range; None when there's nothing to show."""
    if not home_abbr or not kickoff_utc:
        return None
    if is_dome(home_abbr):
        return {'dome': True}
    now = now or datetime.now(timezone.utc)
    if kickoff_utc < now - timedelta(hours=4) or kickoff_utc > now + timedelta(days=15):
        return None
    wx = summarize(_hourly(home_abbr), kickoff_utc)
    if wx:
        wx['dome'] = False
    return wx
