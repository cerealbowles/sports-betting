import warnings
warnings.filterwarnings('ignore', message='.*timezone.*')

# Load .env before any other import — odds_history.py and this module both
# read os.environ.get(...) at import time (DB_PATH). Without this, .env
# silently does nothing unless the parent shell happened to export the same
# vars itself.
from dotenv import load_dotenv
load_dotenv()

from urllib.parse import urlencode
from flask import Flask, request, redirect, url_for, render_template, abort, jsonify, make_response, send_from_directory
from markupsafe import Markup
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text, event
from sqlalchemy.engine import Engine
from datetime import datetime, timezone, timedelta
from collections import defaultdict, Counter
import csv
import gzip
import io
import json
import os
import math
import re
import time
import threading
import atexit
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import mlb_api
import mlb_model
import mlb_game_detail
import nhl_api
import nhl_model
import nhl_game_detail
import nfl_api
import nfl_model
import nfl_fantasy
import nfl_fd_salaries
import nfl_recap
import nfl_stats_db
import nfl_game_detail
import nfl_sim_detail
import cfb_api
import cfb_model
import cfb_game_detail
import nba_api
import nba_model
import nba_fantasy
import nba_stats_db
import nba_game_detail
import wnba_api
import wnba_model
import wnba_game_detail
import cbb_api
import cbb_model
import cbb_game_detail
import injuries_api
import espn_fantasy
import market_anchor
import nfl_weather
import nfl_props
import market_edge_calibration
import spread_proxy
import spread_model
import team_venues
import slate_overview
import loader_state
import paper_ledger
import bball_total_model
import football_total_model
import hockey_total_model
import mlb_total_model
from zoneinfo import ZoneInfo
from dt_fmt import fmt as _fmt

_ET = ZoneInfo('America/New_York')
# Matches the trailing hour-bucket odds_api._normalize appends to a
# game_key (e.g. "..._2026-10-28T19") — stripped when odds_history's
# game_key is turned into a human-readable matchup label (/whispers).
_ODDS_GAME_KEY_HOUR_RE = re.compile(r'_\d{4}-\d{2}-\d{2}T\d{2}$')

# app.py
# Simple Flask app for sports betting with Kelly criterion, open/closed bets and space to tweak formula using historical bets.

app = Flask(__name__)
app.jinja_env.filters['fmt'] = _fmt

# ── Season-phase badges ──────────────────────────────────────────────────────
# Each sport's current phase (preseason/regular/postseason), surfaced as a
# small badge wherever a sport's name/header appears so an off night doesn't
# read as "no games today" when it's actually "this league isn't in regular
# season at all right now" (e.g. NBA preseason, MLB/WNBA postseason). Backed
# by each *_api.py module's own get_season_phase() (reuses that module's
# existing scoreboard cache — no extra API calls in the common case); cached
# here for a few hours since this changes at most a handful of times a year,
# with a short retry window on failure so a transient network blip doesn't
# hide the badge all day.
_SEASON_PHASE_FNS = {
    'MLB':  mlb_api.get_season_phase,
    'NHL':  nhl_api.get_season_phase,
    'NFL':  nfl_api.get_season_phase,
    'CFB':  cfb_api.get_season_phase,
    'NBA':  nba_api.get_season_phase,
    'WNBA': wnba_api.get_season_phase,
    'CBB':  cbb_api.get_season_phase,
}
_SEASON_PHASE_CACHE = {}
_SEASON_PHASE_LOCK = threading.Lock()
_SEASON_PHASE_TTL_OK   = 6 * 3600   # 6h — phase barely changes
_SEASON_PHASE_TTL_FAIL = 600        # 10m — retry soon after a fetch failure


def _get_season_phase(sport):
    """'preseason' / 'regular' / 'postseason' / None (unknown sport, fetch
    failure, or true offseason — nothing to badge in any of those cases)."""
    sport = (sport or '').upper()
    fn = _SEASON_PHASE_FNS.get(sport)
    if fn is None:
        return None
    now = time.time()

    def _fresh(s):
        with _SEASON_PHASE_LOCK:
            cached = _SEASON_PHASE_CACHE.get(s)
        if cached is None:
            return False
        phase, ts = cached
        return now - ts < (_SEASON_PHASE_TTL_OK if phase else _SEASON_PHASE_TTL_FAIL)

    if not _fresh(sport):
        # The nav badges ask for every sport in one render, so a miss
        # refreshes all the stale ones at once, in parallel — one at a time
        # they added ~3-4s to every cold page.
        def _fetch(s):
            try:
                phase = _SEASON_PHASE_FNS[s]()
            except Exception:
                phase = None
            with _SEASON_PHASE_LOCK:
                _SEASON_PHASE_CACHE[s] = (phase, now)

        stale = [s for s in _SEASON_PHASE_FNS if not _fresh(s)]
        with ThreadPoolExecutor(max_workers=len(stale)) as pool:
            list(pool.map(_fetch, stale))
    with _SEASON_PHASE_LOCK:
        return _SEASON_PHASE_CACHE[sport][0]


app.jinja_env.globals['season_phase'] = _get_season_phase


def in_season(sport):
  """False only when the sport's own schedule says it's the offseason
  (MLB and the WNBA in winter): those sports drop out of the sport tabs,
  Today and the background refreshes until their preseason window opens.
  A failed season lookup (None) keeps the sport visible."""
  return _get_season_phase(sport) != 'offseason'


app.jinja_env.globals['in_season'] = in_season

# DB_PATH can be overridden via env var — used to mount a persistent Docker volume.
# Defaults to ./instance/bets.db for local dev (matches Flask's default instance folder).
_DB_PATH = os.environ.get('DB_PATH', os.path.join(app.instance_path, 'bets.db'))
os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
loader_state.init(os.path.join(os.path.dirname(_DB_PATH), '.loader'))
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{_DB_PATH}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
# sqlite3's own default busy timeout (5s) is too short once more than one
# process/thread writes this file around the same moment — the live app's
# own cron writes (odds polling, bet settlement) plus any offline backfill
# script (nba_boxscore_pace_backfill.py's per-game play-by-play commits,
# in particular — confirmed live: a 1200+ game backfill run hit "database
# is locked" repeatedly against this same file). 30s gives a contending
# writer time to finish its own (normally sub-second) transaction instead
# of failing outright.
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {'connect_args': {'timeout': 30}}
db = SQLAlchemy(app)


@event.listens_for(Engine, 'connect')
def _sqlite_wal_mode(dbapi_conn, _record):
    """WAL instead of sqlite's default rollback-journal mode — a writer no
    longer blocks concurrent readers (just other writers), which matters now
    that multiple gunicorn worker processes (see Dockerfile) can have
    connections open against this same file at once, on top of the cron
    writes/offline backfills the 30s busy_timeout above already exists for.
    journal_mode is a persistent, one-time property of the database file
    itself (sqlite re-reads it from the file header), so this is a no-op on
    every connection after the first ever."""
    cur = dbapi_conn.cursor()
    cur.execute('PRAGMA journal_mode=WAL')
    cur.close()

_STYLES_MTIME = str(int(os.path.getmtime(os.path.join(app.static_folder, 'styles.css'))))
_LOADER_MTIME = str(int(os.path.getmtime(os.path.join(app.static_folder, 'loader.js'))))
_MAIN_MTIME = str(int(os.path.getmtime(os.path.join(app.static_folder, 'main.js'))))


@app.context_processor
def _inject_asset_version():
    """Cache-bust styles.css, loader.js and main.js so browsers (and the service
    worker's cache-first /static/ handling) pick up changes without a hard refresh."""
    return {'styles_version': _STYLES_MTIME, 'loader_version': _LOADER_MTIME, 'main_version': _MAIN_MTIME}


_GZIP_TYPES = ('text/html', 'text/css', 'application/json', 'application/javascript', 'text/javascript')


@app.after_request
def _gzip_response(resp):
    """Gzip text responses. The fantasy/recap/defense pages are ~1MB of HTML
    each and gunicorn serves them uncompressed; gzip takes them to ~100KB.
    Streams (the SSE refresh endpoints) and file passthroughs are left alone."""
    if (resp.direct_passthrough or resp.is_streamed or resp.status_code < 200
        or resp.status_code >= 300 or 'Content-Encoding' in resp.headers
        or resp.mimetype not in _GZIP_TYPES
        or 'gzip' not in request.headers.get('Accept-Encoding', '').lower()):
      return resp
    data = resp.get_data()
    if len(data) < 1024:
      return resp
    resp.set_data(gzip.compress(data, compresslevel=5))
    resp.headers['Content-Encoding'] = 'gzip'
    resp.headers['Content-Length'] = resp.content_length
    resp.vary.add('Accept-Encoding')
    return resp

# Models
class Setting(db.Model):
  id = db.Column(db.Integer, primary_key=True)
  bankroll = db.Column(db.Float, default=20)
  percent_bankroll = db.Column(db.Float, default=0.25)  # fraction of bankroll
  discord_webhook_url = db.Column(db.Text, default='')   # the "Default" Discord channel
  # Per-channel webhooks + per-alert on/off — see discord_alerts.py.
  discord_channels_json = db.Column(db.Text, default='{}')
  alert_prefs_json      = db.Column(db.Text, default='{}')
  favorite_teams_json = db.Column(db.Text, default='{}')  # {"NFL": ["Chicago Bears", ...], ...}
  show_lines = db.Column(db.Boolean, default=True)  # odds chips on game-card summaries (header toggle)
  # The Lab's matchup adjustment: adj = sim value x (1 + grade pct/100 x this).
  # 0.4 is the design's starting guess, not a fitted number.
  matchup_damping = db.Column(db.Float, default=0.4)

class AlertSent(db.Model):
  """One row per Discord alert actually posted, keyed by a sender-chosen
  dedupe_key (e.g. "picks_changed:<game_key>") so a restart, a
  re-poll or two overlapping warmer runs never send the same alert twice.
  See _send_alert()."""
  __tablename__ = 'alert_sent'
  id         = db.Column(db.Integer, primary_key=True)
  alert_key  = db.Column(db.String(40), nullable=False, index=True)
  dedupe_key = db.Column(db.String(300), nullable=False, unique=True)
  sent_at    = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


# ── Legacy manual-bet tables ────────────────────────────────────────────────
# OpenBet / DraftBet / ClosedBet backed the manual bet tracker, removed in
# favor of the paper ledger (PaperPick, below). Nothing reads or writes them
# any more; the models stay so the tables and their history are kept as-is
# in existing databases.
class OpenBet(db.Model):
  id = db.Column(db.Integer, primary_key=True)
  name = db.Column(db.String(200))
  odds = db.Column(db.Float)  # decimal odds
  prob = db.Column(db.Float)  # user's estimated win probability (0-1)
  stake = db.Column(db.Float)
  sport = db.Column(db.String(100), default='')
  bet_type = db.Column(db.String(50), default='Moneyline')
  created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
  eventstart = db.Column(db.DateTime, default=None)
  notes = db.Column(db.Text, default='')
  game_key = db.Column(db.String(300), default='')  # odds_history lookup key
  bet_side = db.Column(db.String(10), default='')   # 'home' or 'away'

class DraftBet(db.Model):
  """A staged bet on the Bet Sheet — same shape as OpenBet, minus anything
  tied to an actual placed wager (no bankroll effect until committed via
  /bet_sheet/place, which converts a DraftBet into a real OpenBet and
  deletes this row). ev_pct is computed once at stage-time from odds/prob
  (see _parse_bet_form's caller) so the sheet can sort by best expected
  return without recomputing edge from scratch."""
  id = db.Column(db.Integer, primary_key=True)
  name = db.Column(db.String(200))
  odds = db.Column(db.Float)  # decimal odds
  prob = db.Column(db.Float)  # model win probability (0-1)
  stake = db.Column(db.Float)
  sport = db.Column(db.String(100), default='')
  bet_type = db.Column(db.String(50), default='Moneyline')
  created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
  eventstart = db.Column(db.DateTime, default=None)
  notes = db.Column(db.Text, default='')
  game_key = db.Column(db.String(300), default='')
  bet_side = db.Column(db.String(10), default='')
  ev_pct = db.Column(db.Float, default=0.0)

class ClosedBet(db.Model):
  id = db.Column(db.Integer, primary_key=True)
  name = db.Column(db.String(200))
  odds = db.Column(db.Float)
  prob = db.Column(db.Float)
  stake = db.Column(db.Float)
  sport = db.Column(db.String(100), default='')
  bet_type = db.Column(db.String(50), default='Moneyline')
  outcome = db.Column(db.String(20))  # 'win' or 'loss'
  profit = db.Column(db.Float)
  closed_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
  eventstart = db.Column(db.DateTime, default=None)
  notes = db.Column(db.Text, default='')
  closing_line   = db.Column(db.Float, default=None)  # decimal odds at settlement
  cashout_amount = db.Column(db.Float, default=None)   # for outcome='cashout': amount received

  @property
  def clv(self):
    """Closing line value % — positive means you got better odds than closing."""
    if self.closing_line and self.closing_line > 0 and self.odds:
      return round((self.odds / self.closing_line - 1) * 100, 1)
    return None

class GamePrediction(db.Model):
  __tablename__ = 'game_predictions'
  id             = db.Column(db.Integer, primary_key=True)
  sport          = db.Column(db.String(10), nullable=False, default='MLB')
  game_date      = db.Column(db.String(10), nullable=False)   # YYYY-MM-DD ET
  game_time_utc  = db.Column(db.String(30), default='')
  home_team      = db.Column(db.String(80), nullable=False)
  away_team      = db.Column(db.String(80), nullable=False)
  home_prob      = db.Column(db.Float)                        # model win prob for home
  away_prob      = db.Column(db.Float)
  home_odds      = db.Column(db.Integer)                      # American odds at prediction time
  away_odds      = db.Column(db.Integer)
  factors_json   = db.Column(db.Text, default='[]')           # [(label, contrib), ...]
  home_score     = db.Column(db.Integer)                      # null until Final
  away_score     = db.Column(db.Integer)
  home_won          = db.Column(db.Boolean)                   # null until Final
  outcome_set_at    = db.Column(db.DateTime(timezone=True))
  edge_grade        = db.Column(db.String(5))                 # A/B/C/– composite grade
  edge_pct          = db.Column(db.Float)                     # model edge % vs vig-free market
  composite_score   = db.Column(db.Float)                     # raw composite score (0-1)
  opening_home_odds = db.Column(db.Integer)                   # first observed odds for this game (never overwritten)
  opening_away_odds = db.Column(db.Integer)
  closing_home_odds = db.Column(db.Integer)                   # odds captured at game-time (CLV)
  closing_away_odds = db.Column(db.Integer)
  pick_clv          = db.Column(db.Float)                     # CLV %: closing_implied - opening_implied for model pick
  pick_roi          = db.Column(db.Float)                     # ROI per unit for model pick (profit or -1)
  daily_rank        = db.Column(db.Integer)                   # recommendation rank on game day (1 = top pick)
  movement_profile  = db.Column(db.String(20))                 # early_sharp/late_sharp/sustained/reversal/flat
  movement_pct      = db.Column(db.Float)                      # total pre-game move on pick side, percentage points
  spread_movement_profile = db.Column(db.String(20))           # same taxonomy, spread market
  spread_movement_pct     = db.Column(db.Float)
  total_movement_profile  = db.Column(db.String(20))           # same taxonomy, total market
  total_movement_pct      = db.Column(db.Float)
  wind_mph       = db.Column(db.Float)                        # at game time, null for domes
  wind_dir       = db.Column(db.String(4))
  spread_open    = db.Column(db.Float)                        # ESPN pickcenter, home-team spread (negative = home favored)
  spread_close   = db.Column(db.Float)
  total_open     = db.Column(db.Float)                        # ESPN pickcenter game total (O/U)
  total_close    = db.Column(db.Float)
  # Spread pick tracking — separate from spread_open/close above (which come
  # from ESPN's pickcenter backfill, for older/display-only rows). These are
  # odds_api's live ESPN/DraftKings scoreboard line captured at prediction
  # time, graded against the model's own spread_proxy cover probability.
  spread_pick_line  = db.Column(db.Float)                     # home-team spread at pick time
  spread_cover_prob = db.Column(db.Float)                     # model P(home covers), via spread_proxy
  spread_home_price = db.Column(db.Integer)                   # American odds to back home ATS
  spread_away_price = db.Column(db.Integer)                   # American odds to back away ATS
  spread_covered    = db.Column(db.Boolean)                   # did HOME cover spread_pick_line; None = push/unresolved
  spread_pick_roi   = db.Column(db.Float)                     # ROI for whichever side the model favored
  # Total (O/U) pick tracking — total_proj/total_over_prob only available
  # going forward (total model output was never persisted historically).
  total_pick_line   = db.Column(db.Float)                     # market total at pick time
  total_proj        = db.Column(db.Float)                     # model's projected total
  total_over_prob   = db.Column(db.Float)                     # model P(over), via _total_over_prob
  total_over_price  = db.Column(db.Integer)
  total_under_price = db.Column(db.Integer)
  total_actual      = db.Column(db.Integer)                   # combined final score
  total_went_over   = db.Column(db.Boolean)                   # did actual total exceed total_pick_line; None = push/unresolved
  total_pick_roi    = db.Column(db.Float)                     # ROI for whichever side the model favored
  total_inputs_json = db.Column(db.Text)                      # raw sport-specific inputs to total_model.predict_total()
                                                                # at pick time (pitcher/bullpen, ppg, gf/ga, etc.) — lets a
                                                                # future total-model recalibration replay this exact game,
                                                                # the same way spread_proxy.py was fit from home_prob history.
  # Blended (team+player ensemble) spread/total tracking — PARALLEL to the
  # team-only columns above, not a replacement. NBA/WNBA only (NFL's player
  # model has no margin/total signal to blend — see nfl_player_model.py).
  # The live Spread/Total buttons still read the team-only signal; these
  # columns exist purely to let the Model Performance page compare "would
  # the blended number have done better" without touching anything live.
  # See nba_ensemble_model.py/wnba_ensemble_model.py's TOTAL_FIT and
  # app.py's _margin_cover_prob() for how these are computed.
  blended_spread_cover_prob = db.Column(db.Float)
  blended_spread_covered    = db.Column(db.Boolean)
  blended_spread_pick_roi   = db.Column(db.Float)
  blended_total_proj        = db.Column(db.Float)
  blended_total_over_prob   = db.Column(db.Float)
  blended_total_went_over   = db.Column(db.Boolean)
  blended_total_pick_roi    = db.Column(db.Float)
  # Snapshot of _best_market_pick(game)'s verdict, captured every cycle while
  # the game is still Preview and frozen the moment it goes Live (same
  # last-value-before-kickoff semantics as home_prob/home_odds above). Lets
  # _edge_recommendations (the non-MLB sports' Recommendations list) show a
  # game's recommendation indefinitely after it starts/finishes, instead of
  # _best_market_pick's live Final/Live exclusion (app.py's
  # `game.get('status') in ('Final', 'Live')` check) making it vanish —
  # mirrors what MLB's _mlb_candidates already does by reconstructing from
  # this table's home_prob/home_odds/away_odds instead. None means either
  # no market cleared the bar at last Preview snapshot, or (for rows from
  # before this feature shipped) it was never captured.
  rec_market     = db.Column(db.String(10))                   # 'ml' or 'spread'
  rec_side       = db.Column(db.String(10))                   # 'home' or 'away'
  rec_abbr       = db.Column(db.String(10))
  rec_label      = db.Column(db.String(30))                   # e.g. "BOS ML" / "BOS -1.5"
  rec_edge       = db.Column(db.Float)
  rec_kelly      = db.Column(db.Float)
  rec_amer_odds  = db.Column(db.Integer)
  rec_ev_pct     = db.Column(db.Float)
  rec_pick_rank  = db.Column(db.String(10))
  rec_pips       = db.Column(db.Integer)
  # The model's own home win prob before market_anchor.py pulled it toward
  # DraftKings (equals home_prob for sports that aren't anchored).
  model_raw_prob = db.Column(db.Float)
  created_at     = db.Column(db.DateTime(timezone=True),
                             default=lambda: datetime.now(timezone.utc))


class PaperPick(db.Model):
  """The model's side on one market of one game, frozen at a fixed moment
  (snapshot 't60' or 'first_rec', see paper_ledger.py), then closed with the
  last pregame line and graded on the final score. Logged for EVERY tracked
  game, recommended or not, so the Model page can judge the model without
  the selection bias of which bets were actually placed. Keyed by the same
  (sport, game_date, home_team, away_team) tuple as GamePrediction."""
  __tablename__ = 'paper_picks'
  id          = db.Column(db.Integer, primary_key=True)
  sport       = db.Column(db.String(10), nullable=False, index=True)
  game_date   = db.Column(db.String(10), nullable=False, index=True)
  home_team   = db.Column(db.String(80), nullable=False)
  away_team   = db.Column(db.String(80), nullable=False)
  game_time_utc = db.Column(db.String(30), default='')
  market      = db.Column(db.String(10), nullable=False)    # 'ml' | 'spread' | 'total'
  snapshot    = db.Column(db.String(10), nullable=False)    # 't60' | 'first_rec'
  side        = db.Column(db.String(5), nullable=False)     # 'home' | 'away' | 'over' | 'under'
  label       = db.Column(db.String(30))                    # "BOS ML" / "BOS -1.5"
  line        = db.Column(db.Float)                         # spread from the picked side's view, or the total
  odds        = db.Column(db.Integer)                       # American price of the picked side
  other_odds  = db.Column(db.Integer)                       # opposite side (for vig-free prob)
  model_prob  = db.Column(db.Float)
  market_prob = db.Column(db.Float)                         # vig-free
  edge        = db.Column(db.Float)                         # pts
  kelly       = db.Column(db.Float)                         # full-Kelly fraction at the posted price
  recommended = db.Column(db.Boolean, default=False)        # did _best_market_pick star this side then
  captured_at = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
  minutes_before = db.Column(db.Integer)                    # minutes to scheduled start at capture
  close_line  = db.Column(db.Float)
  close_odds  = db.Column(db.Integer)
  close_other_odds = db.Column(db.Integer)
  clv_prob    = db.Column(db.Float)                         # pts of vig-free prob gained vs close
  clv_pts     = db.Column(db.Float)                         # spread points gained vs close
  result      = db.Column(db.String(5))                     # 'win' | 'loss' | 'push'
  profit      = db.Column(db.Float)                         # per 1u
  graded_at   = db.Column(db.DateTime(timezone=True))

  __table_args__ = (db.UniqueConstraint('sport', 'game_date', 'home_team', 'away_team',
                                        'market', 'snapshot', name='uq_paper_pick'),)


class PlayerGameStat(db.Model):
  """One player's box score line from one finalized game — the local stats
  warehouse this app's per-sport roster/model modules read from instead of
  re-fetching a player's gamelog from the live API on every cache miss.
  Sport-agnostic schema (a `sport` column, not a separate table per sport)
  so the same table serves NBA now and MLB/NHL/NFL/etc. later — not every
  column applies to every sport (e.g. `fga`/`fta` are basketball-specific),
  so sport-specific modules are expected to only read/write the columns
  they understand and leave the rest null. See nba_stats_db.py for the NBA
  read/write layer and nba_stats_backfill.py for the initial backfill.

  `stats_json` exists for sports whose box score doesn't fit a flat set of
  columns at all — football's splits into ~10 independent categories
  (passing/rushing/receiving/defensive/kicking/...) that vary entirely by
  position, so exploding them into dedicated columns the way basketball's
  fga/fgm/etc. above does would mean dozens of columns almost always null
  for any given player. NFL (see nfl_stats_db.py) stores its full per-
  category stat breakdown there instead and leaves the basketball-specific
  columns null, the same "only use what applies" rule as the rest of this
  table — just at the JSON-blob granularity instead of the column one.
  """
  __tablename__ = 'player_game_stats'
  id            = db.Column(db.Integer, primary_key=True)
  sport         = db.Column(db.String(10), nullable=False, index=True)
  game_id       = db.Column(db.String(20), nullable=False, index=True)   # source API's event/game id
  game_date     = db.Column(db.String(10), nullable=False, index=True)   # YYYY-MM-DD, source's own game date
  season        = db.Column(db.Integer)                                 # e.g. 2026 == the 2026-27 NBA season
  game_type     = db.Column(db.String(12))                              # 'preseason' | 'regular' | 'postseason'
  player_id     = db.Column(db.String(20), nullable=False, index=True)  # source API's athlete id
  player_name   = db.Column(db.String(80), nullable=False)
  team_id       = db.Column(db.String(20), nullable=False, index=True)
  opponent_id   = db.Column(db.String(20))
  is_home       = db.Column(db.Boolean)
  starter       = db.Column(db.Boolean)
  did_not_play  = db.Column(db.Boolean, default=False)
  minutes       = db.Column(db.Float)
  points        = db.Column(db.Float)
  rebounds      = db.Column(db.Float)
  assists       = db.Column(db.Float)
  steals        = db.Column(db.Float)
  blocks        = db.Column(db.Float)
  turnovers     = db.Column(db.Float)
  fouls         = db.Column(db.Float)
  fga           = db.Column(db.Float)   # field goals attempted (basketball)
  fgm           = db.Column(db.Float)
  fta           = db.Column(db.Float)   # free throws attempted (basketball)
  ftm           = db.Column(db.Float)
  three_pa      = db.Column(db.Float)
  three_pm      = db.Column(db.Float)
  plus_minus    = db.Column(db.Float)
  position      = db.Column(db.String(10))   # e.g. 'QB', 'WR' (football); null where not applicable
  stats_json    = db.Column(db.Text)         # full per-category stat breakdown (football) — see class docstring
  created_at    = db.Column(db.DateTime(timezone=True),
                             default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('sport', 'game_id', 'player_id', name='uq_player_game'),)


class TeamGameStat(db.Model):
  """One team's result from one finalized game — the local equivalent of
  each sport's live "season game log" fetch (e.g. nba_api._get_season_game_log),
  kept here so a team's recent-form/PPG inputs can come from a DB query
  instead of a live API call. Same sport-agnostic-table approach as
  PlayerGameStat above."""
  __tablename__ = 'team_game_stats'
  id            = db.Column(db.Integer, primary_key=True)
  sport         = db.Column(db.String(10), nullable=False, index=True)
  game_id       = db.Column(db.String(20), nullable=False, index=True)
  game_date     = db.Column(db.String(10), nullable=False, index=True)
  season        = db.Column(db.Integer)
  game_type     = db.Column(db.String(12))
  team_id       = db.Column(db.String(20), nullable=False, index=True)
  team_name     = db.Column(db.String(80))     # denormalized so season-log consumers (keyed by
  opponent_id   = db.Column(db.String(20))     # team display name, not id) need no join/lookup
  opponent_name = db.Column(db.String(80))
  is_home       = db.Column(db.Boolean)
  points        = db.Column(db.Float)
  points_allowed = db.Column(db.Float)
  won           = db.Column(db.Boolean)
  # NFL-only "defense vs position" line for this one game: FanDuel fantasy
  # points this team's defense allowed to the OPPOSING offense's players,
  # bucketed the same way nfl_fantasy.classify_bucket()/ROSTER_BUCKET
  # group projections (QB / RB / REC-combined WR+TE) — not populated for
  # other sports, same "only use what applies" convention as fga/fgm above
  # being basketball-only. Written by nfl_stats_db.ingest_team_defense_vs_
  # position() from the same box score ingest_player_stats() already
  # fetches, so no extra API calls. See that function's docstring for why
  # this is a derived/stored column rather than recomputed on demand.
  fpts_allowed_qb  = db.Column(db.Float)
  fpts_allowed_rb  = db.Column(db.Float)
  fpts_allowed_rec = db.Column(db.Float)
  # NFL-only defense splits, derived from nfl_playbyplay_api.parse_play_
  # splits()'s 'team_allowed' output — see that module's docstring for the
  # "explosive run/pass" threshold and red-zone definition used here.
  # Written by nfl_stats_db.ingest_play_by_play() alongside the raw
  # NflPlay rows below, from the same parsed play-by-play (zero extra
  # fetches).
  long_plays_allowed    = db.Column(db.Integer)
  redzone_trips_allowed = db.Column(db.Integer)
  redzone_tds_allowed   = db.Column(db.Integer)
  # NFL-only weather at kickoff — null for domes/retractable roofs (same
  # convention as nfl_api._parse_weather) AND for any game this wasn't
  # captured for in time: ESPN only carries weather in a live/near-term
  # window and drops it off completed games (confirmed live — a finished,
  # outdoor, cold-weather game returned null), so this is populated
  # best-effort from nfl_api._build_game()'s live path only, going
  # forward from whenever this column was added — never backfillable for
  # games that were already Final by then. Denormalized onto both teams'
  # rows for the same game, same convention as team_name/opponent_name
  # above.
  weather_temp       = db.Column(db.Float)
  weather_wind_mph    = db.Column(db.Float)
  weather_precip_pct  = db.Column(db.Float)
  # NBA/WNBA-only pace components (bball_total_model.py's possession
  # estimator: FGA - OREB + TOV + 0.44*FTA) for THIS team in THIS one game —
  # written by nba_api.py/wnba_api.py's Final-game ingest from the same
  # boxscore summary fetch already made for player lines, zero extra calls.
  # Lets a team's point-in-time pace entering any future game be computed
  # from real per-game history instead of only ESPN's live, current-only
  # team-statistics aggregate (which has no "as of this past date" mode —
  # see nba_total_backfill.py, which reconstructs 2025's missing total_proj
  # from these once backfilled).
  fga  = db.Column(db.Float)
  oreb = db.Column(db.Float)
  tov  = db.Column(db.Float)
  fta  = db.Column(db.Float)
  created_at    = db.Column(db.DateTime(timezone=True),
                             default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('sport', 'game_id', 'team_id', name='uq_team_game'),)


class NflPlay(db.Model):
  """One individual play from one NFL game's play-by-play (ESPN's
  `summary?event=` `drives.previous[].plays[]`), parsed by
  nfl_playbyplay_api.parse_play_splits() and written by nfl_stats_db.
  ingest_play_by_play(). A deliberate departure from this app's usual
  "store aggregates, not raw events" convention (see PlayerGameStat's
  class docstring for that convention elsewhere) — see nfl_playbyplay_
  api.py's module docstring for why raw plays are kept here instead of
  being discarded after aggregation.

  Scope: offensive scrimmage plays (rush, pass — complete/incomplete/TD —,
  sack, penalty) this app's parser fully attributes to a participant, PLUS
  (as of this column set) special-teams and turnover-result plays (punt,
  kickoff, field goal good/missed, interception return, fumble recovery)
  — stored for their down/distance/field-position/turnover/scoring signal
  even though this parser doesn't resolve a specific punter/kicker/
  returner for them. Clock-management plays (kneels, spiked balls,
  timeouts, period-end markers) are still not stored — no down/distance/
  yardage signal to capture there at all. ESPN's free play-by-play DOES
  carry all of the above as real, distinctly-typed plays (confirmed live,
  2026-10-14) — an earlier version of this table's docstring described
  special-teams/turnover plays as out of ESPN's own scope, which was
  wrong: they were simply never given a parser branch, so every such
  play silently fell through and was never written here at all. That
  also explains why is_turnover looked permanently unset on real
  interception/fumble plays before this fix — see git history for the
  fix and nfl_playbyplay_backfill.py for the one-time re-ingest of
  already-stored games.

  participant ids (passer_id/rusher_id/receiver_id/penalty_player_id) are
  frequently NULL — ESPN's free play-by-play has no structured athlete-id
  field at all, just prose this app's parser resolves via regex (see
  nfl_playbyplay_api.py's module docstring for its real, measured,
  documented accuracy and gaps). A null participant means attribution
  genuinely failed for that one play, not a missing fetch — the play
  itself (text, down/distance, yards, red-zone flag) is still stored."""
  __tablename__ = 'nfl_plays'
  id               = db.Column(db.Integer, primary_key=True)
  game_id          = db.Column(db.String(20), nullable=False, index=True)
  play_id          = db.Column(db.String(30), nullable=False)
  drive_id         = db.Column(db.String(30))
  sequence_number  = db.Column(db.String(10))
  season           = db.Column(db.Integer)
  game_date        = db.Column(db.String(10), index=True)
  offense_team_id  = db.Column(db.String(20), index=True)
  defense_team_id  = db.Column(db.String(20), index=True)
  play_type        = db.Column(db.String(40))   # ESPN's type.text: 'Rush', 'Pass Reception', 'Penalty', ...
  text             = db.Column(db.Text)          # raw play description, verbatim
  down             = db.Column(db.Integer)
  distance         = db.Column(db.Integer)
  yards_to_endzone = db.Column(db.Integer)
  yards_gained     = db.Column(db.Float)
  is_scoring_play  = db.Column(db.Boolean)
  is_redzone       = db.Column(db.Boolean)
  is_turnover      = db.Column(db.Boolean)
  is_no_play       = db.Column(db.Boolean)       # down replayed (accepted penalty) — see nfl_playbyplay_api.py
  period           = db.Column(db.Integer)
  clock            = db.Column(db.String(10))
  pass_depth       = db.Column(db.String(10))    # 'short' | 'deep' | NULL for non-pass plays
  yards_after_catch = db.Column(db.Float)
  passer_id        = db.Column(db.String(20))
  rusher_id        = db.Column(db.String(20))
  receiver_id      = db.Column(db.String(20))
  penalty_team_id   = db.Column(db.String(20))
  penalty_player_id = db.Column(db.String(20))
  penalty_type      = db.Column(db.String(60))
  penalty_yards     = db.Column(db.Integer)
  penalty_status    = db.Column(db.String(20))   # 'Accepted' | 'Declined' | 'No Play'
  # The play's resulting state, straight from ESPN's own `end` object —
  # added alongside special-teams play types (Punt/Kickoff/Field Goal/
  # Pass Interception Return/Fumble Recovery, previously silently dropped
  # entirely, see nfl_playbyplay_api.py's module docstring) because those
  # plays don't have a simple "yards_gained off the start spot" relationship
  # the way a rush/pass does (a punt's statYardage is RETURN yardage, not
  # punt distance; a turnover's end spot depends on the return). Captured
  # generically for every play type, not just the new ones, since it's
  # also a more accurate source of the end-of-play state than re-deriving
  # it from down/distance/yards_gained the way callers previously had to.
  end_down             = db.Column(db.Integer)
  end_distance         = db.Column(db.Integer)
  end_yards_to_endzone = db.Column(db.Integer)
  end_team_id          = db.Column(db.String(20))  # team in possession AFTER the play (changes on turnovers/punts)
  created_at       = db.Column(db.DateTime(timezone=True),
                                default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('game_id', 'play_id', name='uq_nfl_play'),)


class NbaPlay(db.Model):
  """One individual play from one NBA game's play-by-play (ESPN's
  `summary?event=` `plays[]`), parsed by nba_playbyplay_api.parse_plays()
  and written by nba_stats_db.ingest_play_by_play(). Same "store raw
  events, not just aggregates" departure NflPlay's docstring explains —
  ESPN's play-by-play isn't guaranteed to stay available forever the way
  its box score totals are.

  participant_ids (JSON list of athlete id strings) is NBA's real
  advantage over NflPlay's passer_id/rusher_id/receiver_id columns: ESPN's
  NBA play-by-play carries structured athlete ids on every play, with no
  prose-regex resolution needed the way NFL's free text requires — see
  nba_playbyplay_api.py's module docstring for why this is stored as one
  ordered list rather than split into named slots (ESPN doesn't label
  which participant is the shooter vs. the assister vs. the rebounder,
  so inventing that structure would be guessing)."""
  __tablename__ = 'nba_plays'
  id               = db.Column(db.Integer, primary_key=True)
  game_id          = db.Column(db.String(20), nullable=False, index=True)
  play_id          = db.Column(db.String(30), nullable=False)
  sequence_number  = db.Column(db.String(10))
  season           = db.Column(db.Integer)
  game_date        = db.Column(db.String(10), index=True)
  game_type        = db.Column(db.String(12))
  team_id          = db.Column(db.String(20), index=True)
  play_type_id     = db.Column(db.String(10))
  play_type        = db.Column(db.String(60))   # ESPN's type.text: 'Jump Shot', 'Layup Shot', 'Turnover', ...
  text             = db.Column(db.Text)          # raw play description, verbatim
  short_description = db.Column(db.String(40))
  period           = db.Column(db.Integer)
  clock            = db.Column(db.String(10))
  home_score       = db.Column(db.Integer)       # running score AFTER this play
  away_score       = db.Column(db.Integer)
  score_value      = db.Column(db.Integer)       # points this play was worth (0 for non-scoring)
  is_scoring_play  = db.Column(db.Boolean)
  is_shooting_play = db.Column(db.Boolean)
  points_attempted = db.Column(db.Integer)       # 2 or 3 for a shot attempt, NULL otherwise
  shot_x           = db.Column(db.Integer)        # ESPN's court-coordinate shot chart location
  shot_y           = db.Column(db.Integer)
  participant_ids  = db.Column(db.Text)          # JSON list of athlete id strings, see class docstring
  created_at       = db.Column(db.DateTime(timezone=True),
                                default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('game_id', 'play_id', name='uq_nba_play'),)


class InjuryStatus(db.Model):
  """A daily snapshot of one player's injury status, as reported by ESPN —
  persisted so (a) we stop re-fetching the live injury endpoint on every
  page load within the same day, and (b) this builds up a real HISTORICAL
  injury record going forward, which this app never had before (the live
  injury report was always fetched fresh and thrown away after rendering
  the page — see nfl_api._parse_injuries()'s prior behavior). That history
  is what lets a future backtest use TRUE pre-game injury knowledge instead
  of nba_player_bootstrap.py-style "who actually played" hindsight — not
  retroactively for games before this table existed (ESPN's injury
  endpoint is current-state-only, no historical lookback), but every day
  from here forward adds one real data point.

  One row per (sport, player_id, date) — a player's status can change
  within a day (e.g. Questionable -> Out), so same-day re-ingestion
  updates the existing row rather than appending a new one; a new row
  only starts the next calendar date. See nfl_stats_db.ingest_injury_report
  for the write side, and get_latest_injury_status for the DB-first read
  that replaces a live ESPN call within the same day.
  """
  __tablename__ = 'injury_status'
  id          = db.Column(db.Integer, primary_key=True)
  sport       = db.Column(db.String(10), nullable=False, index=True)
  date        = db.Column(db.String(10), nullable=False, index=True)   # YYYY-MM-DD ET, date this snapshot was recorded
  team_id     = db.Column(db.String(20), nullable=False, index=True)
  player_id   = db.Column(db.String(20), nullable=False, index=True)
  player_name = db.Column(db.String(80), nullable=False)
  position    = db.Column(db.String(10))
  status      = db.Column(db.String(20), nullable=False)   # ESPN's own label: 'Out', 'Doubtful', 'Questionable', ...
  created_at  = db.Column(db.DateTime(timezone=True),
                           default=lambda: datetime.now(timezone.utc))
  updated_at  = db.Column(db.DateTime(timezone=True),
                           default=lambda: datetime.now(timezone.utc),
                           onupdate=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('sport', 'date', 'player_id', name='uq_injury_status'),)


class NewsSentiment(db.Model):
  """One row per (article, matched player-or-team) — NOT a daily upsert
  snapshot like InjuryStatus above, because several articles can land for
  the same player on the same day with different sentiment, and
  collapsing them into one row per day would throw that signal away. The
  (source, url, player_id) unique constraint instead makes re-running
  nfl_news.py's ingestion over an overlapping lookback window idempotent —
  an already-seen article/player pair is simply skipped, not merged.

  team_id/player_id are both nullable: a team-only mention (no specific
  player identified) stores player_id=None. sentiment_score comes from
  news_sentiment.score_text() — a hand-maintained keyword lexicon, not an
  LLM call or trained model (see that module's docstring for why) —
  bounded to roughly [-1, 1]. matched_terms_json records exactly which
  lexicon phrases fired, purely for auditing a score after the fact.

  `sport` was always the discriminator here, not NFL-specific, even
  though this table started out NFL-only — nfl_news.py's fetch/match/
  score/persist engine was split into news_ingest.py so CFB/NHL/NBA/
  WNBA/MLB news (cfb_news.py/nhl_news.py/nba_news.py/wnba_news.py/
  mlb_news.py) land in this same table via their own daily scheduler job.

  Built for the same reason InjuryStatus was: there's no retroactive
  history (RSS/news endpoints are current-state-only), so this only
  starts accumulating real backtestable data from whenever ingestion
  first runs forward — see nfl_news_backtest.py (NFL-only backtest for
  now; the other sports don't yet have an equivalent fantasy-performance
  model to correlate sentiment against).
  """
  __tablename__ = 'news_sentiment'
  id                 = db.Column(db.Integer, primary_key=True)
  sport              = db.Column(db.String(10), nullable=False, index=True)
  date               = db.Column(db.String(10), nullable=False, index=True)   # YYYY-MM-DD ET, ingestion date
  published_at       = db.Column(db.DateTime(timezone=True))                  # article's own pubDate, if known
  team_id            = db.Column(db.String(20), index=True)
  player_id          = db.Column(db.String(20), index=True)
  player_name        = db.Column(db.String(80))
  source             = db.Column(db.String(40), nullable=False)
  headline           = db.Column(db.String(300), nullable=False)
  url                = db.Column(db.String(500), nullable=False)
  raw_snippet        = db.Column(db.Text)
  sentiment_score    = db.Column(db.Float, nullable=False)
  matched_terms_json = db.Column(db.Text, default='[]')
  created_at         = db.Column(db.DateTime(timezone=True),
                                  default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('source', 'url', 'player_id', name='uq_news_article_player'),)


class NflRecapWeek(db.Model):
  """One already-completed NFL week's permanently-settled season-recap
  result — see nfl_recap.py for the compute flow. A past week's outcome
  never changes once every game is Final, so each (season, week) is
  computed and written here EXACTLY ONCE rather than recomputed on every
  page view — building the pool alone costs a live ESPN roster fetch per
  team (nfl_fantasy.build_player_pool()), the same cost the live /nfl/
  lineup page pays on every cold cache hit.

  Stores both the 'recommended' lineup (built the same way the live page
  would have, using ONLY data strictly before that week's own cutoff_date
  — no leakage — then optimized for PROJECTED points) and 'best_possible'
  (the identical pool/salaries, but optimized for ACTUAL points instead)
  — both ultimately scored by real results. Each lineup's 9 picks are
  JSON (same "compound/variable shape -> JSON blob, scalar summary -> real
  column" split PlayerGameStat.stats_json already uses elsewhere in this
  file) — totals stay real columns so a listing page can display them
  without parsing JSON per row.

  is_feasible=False (every other column left null) means this week didn't
  have enough pre-cutoff stored history to fill a full lineup — expected
  for a season's earliest tracked week(s) — stored explicitly so a page
  visit doesn't retry the roster-fetch-heavy computation every time.
  """
  __tablename__ = 'nfl_recap_weeks'
  id                       = db.Column(db.Integer, primary_key=True)
  season                   = db.Column(db.Integer, nullable=False, index=True)
  week                     = db.Column(db.Integer, nullable=False, index=True)
  cutoff_date              = db.Column(db.String(10))   # YYYY-MM-DD ET, this week's earliest game date
  is_feasible              = db.Column(db.Boolean, nullable=False, default=False)
  recommended_salary       = db.Column(db.Integer)
  recommended_projection   = db.Column(db.Float)
  recommended_actual       = db.Column(db.Float)
  recommended_players_json = db.Column(db.Text)
  # Sim Median / Sim Ceiling — the other two /nfl/lineup objectives (see
  # nfl_fantasy.attach_sim_data()), added after this table/row shape
  # already existed — see get_or_compute_week_recap()'s self-heal check
  # (sim_median_actual IS NULL) for how already-persisted rows pick these
  # up on their first view post-deploy instead of staying permanently null.
  sim_median_salary        = db.Column(db.Integer)
  sim_median_actual        = db.Column(db.Float)
  sim_median_players_json  = db.Column(db.Text)
  sim_ceiling_salary       = db.Column(db.Integer)
  sim_ceiling_actual       = db.Column(db.Float)
  sim_ceiling_players_json = db.Column(db.Text)
  best_salary              = db.Column(db.Integer)
  best_actual              = db.Column(db.Float)
  best_players_json        = db.Column(db.Text)
  # The week's TOP_PLAYERS_LIMIT highest real actual-point scorers PER
  # POSITION (nfl_recap.compute_week_recap()) — a flat cross-position
  # ranking is dominated by QBs (highest-scoring position on average, but
  # a lineup only ever rosters one), so this is grouped: {'QB': [...],
  # 'RB': [...], ...}. Lets the page show where a picked player actually
  # ranked against their real positional peers that week. Added alongside
  # sim_median/sim_ceiling's own later addition; same self-heal
  # convention. Supersedes an earlier flat-ranking top_players_json
  # column (no longer written to, left in place — this app has no DROP
  # COLUMN mechanism, same as every other superseded column here).
  top_players_by_position_json = db.Column(db.Text)
  # COMPARISON_LINEUP_COUNT (150) real total_actual scores from alternative
  # PRE-GAME lineups (nfl_recap._generate_comparison_lineups() — each one
  # the ILP-optimal lineup under a randomly-weighted blend of this week's
  # projection/sim_median/sim_ceiling, never 'actual' itself, which would
  # be look-ahead bias). Lets the page show what PERCENTILE our actual
  # picks landed at among a population of other defensible pre-game
  # lineups, not just how they compare to the single hindsight-optimal
  # one. Sorted list, not each trial's full lineup — the question is
  # "where do we fall," not "what were the other lineups." Same self-heal
  # convention as the two fields above it.
  comparison_lineup_scores_json = db.Column(db.Text)
  created_at               = db.Column(db.DateTime(timezone=True),
                                        default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('season', 'week', name='uq_nfl_recap_week'),)


class NflFdSalary(db.Model):
  """Real FanDuel prices from an uploaded players-list CSV (see
  nfl_fd_salaries.py). One row per player per FanDuel slate; a slate is one
  contest's player pool (a main slate, or a single game). season/week are
  the Lab week the file was uploaded from. Feeds the Lab's value column and
  real-price builds, and nfl_value_backtest.py's grading once games finish."""
  __tablename__ = 'nfl_fd_salaries'
  __table_args__ = (db.UniqueConstraint('slate_id', 'position', 'team', 'norm_name', name='uq_fd_slate_player'),)
  id              = db.Column(db.Integer, primary_key=True)
  season          = db.Column(db.Integer, nullable=False, index=True)
  week            = db.Column(db.Integer, nullable=False, index=True)
  slate_id        = db.Column(db.String(40), nullable=False, index=True)
  fd_id           = db.Column(db.String(40))
  name            = db.Column(db.String(80), nullable=False)
  norm_name       = db.Column(db.String(80), nullable=False)
  position        = db.Column(db.String(4), nullable=False)
  team            = db.Column(db.String(5), nullable=False)
  game            = db.Column(db.String(12), nullable=False)
  salary          = db.Column(db.Integer, nullable=False)
  fppg            = db.Column(db.Float)
  roster_position = db.Column(db.String(40))
  injury          = db.Column(db.String(8))
  uploaded_at     = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

  def as_row(self):
    return {'fd_id': self.fd_id, 'name': self.name, 'norm': self.norm_name, 'position': self.position,
            'team': self.team, 'game': self.game, 'salary': self.salary, 'fppg': self.fppg,
            'roster_position': self.roster_position, 'injury': self.injury or ''}


class NflSimResult(db.Model):
  """One player's simulated-fantasy-outcome summary for one upcoming NFL
  week, written by nfl_game_simulator.simulate_week() from a DAILY
  BACKGROUND JOB (see _simulate_nfl_week()'s cron registration below) —
  never computed on a live request. A full-slate simulation at a useful
  draw count (100+ games per matchup, pure Python, no numpy) takes
  minutes, not the sub-3-second budget a page load gets elsewhere in this
  app (see nfl_fantasy.build_player_pool()'s own docstring for that
  budget) — so /nfl/simulations reads this table instead of re-running
  anything. See nfl_game_simulator.py's module docstring for what the
  simulation itself does and doesn't model.

  Upserts on (season, week, player_id) — each day's run OVERWRITES the
  previous one for the same week rather than accumulating a run history,
  since what matters to the page is "today's best estimate," not a time
  series of estimates (unlike NflRecapWeek, which stores a PAST week's
  permanently-settled result exactly once — this is a rolling estimate
  for a week that hasn't been played yet, recomputed daily as usage
  shares/injury news shift through the week).

  sim_draws_json keeps every individual simulated-game point total (not
  just min/median/max) — same "store the raw data, not just aggregates"
  reasoning as NflPlay's raw-play rows — so a future UI could show a real
  distribution (a histogram, a specific percentile) without re-running
  the simulation."""
  __tablename__ = 'nfl_sim_results'
  id              = db.Column(db.Integer, primary_key=True)
  season          = db.Column(db.Integer, nullable=False, index=True)
  week            = db.Column(db.Integer, nullable=False, index=True)
  game_id         = db.Column(db.String(20), nullable=False, index=True)
  team_id         = db.Column(db.String(20), nullable=False, index=True)
  opponent_id     = db.Column(db.String(20))
  player_id       = db.Column(db.String(20), nullable=False, index=True)
  player_name     = db.Column(db.String(80))
  position        = db.Column(db.String(10))
  n_draws         = db.Column(db.Integer, nullable=False)
  sim_min         = db.Column(db.Float, nullable=False)
  sim_median      = db.Column(db.Float, nullable=False)
  sim_max         = db.Column(db.Float, nullable=False)
  sim_mean        = db.Column(db.Float, nullable=False)
  sim_draws_json  = db.Column(db.Text)
  # {field: median} across this player's raw simulated box-score categories
  # (passingYards, rushingTouchdowns, receptions, ...) — see nfl_game_
  # simulator.simulate_matchup()'s 'sim_stats' output. NULL for a DST_*
  # entry (no offensive categories) or a player who never touched the ball
  # in any draw — lets /nfl/simulations compare predicted STAT LINES, not
  # just fantasy points, against a Final game's real box score.
  sim_stats_json  = db.Column(db.Text)
  computed_at     = db.Column(db.DateTime(timezone=True),
                               default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('season', 'week', 'player_id', name='uq_nfl_sim_result'),)


class NflProjectionSnapshot(db.Model):
  """Each player's projection as it stood before kickoff, so the combined
  projection can be graded later (/stats/matchups/record) — nothing else
  stores the projection point-in-time. Upserted while the player's game is
  still Preview (see _snapshot_nfl_projections), never touched after."""
  __tablename__ = 'nfl_projection_snapshot'
  id           = db.Column(db.Integer, primary_key=True)
  season       = db.Column(db.Integer, nullable=False, index=True)
  week         = db.Column(db.Integer, nullable=False, index=True)
  game_id      = db.Column(db.String(20), nullable=False, index=True)
  player_id    = db.Column(db.String(20), nullable=False, index=True)
  player_name  = db.Column(db.String(80))
  position     = db.Column(db.String(10))
  team         = db.Column(db.String(10))
  projection   = db.Column(db.Float)
  combined     = db.Column(db.Float)
  comb_floor   = db.Column(db.Float)
  comb_ceiling = db.Column(db.Float)
  implied_pts  = db.Column(db.Float)
  sim_median   = db.Column(db.Float)
  recorded_at  = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
  __table_args__ = (db.UniqueConstraint('season', 'week', 'player_id', name='uq_nfl_proj_snap'),)


class NflSimGame(db.Model):
  """Team-score-level companion to NflSimResult's per-player rows — one
  row per (season, week, game_id) summarizing nfl_game_simulator.
  simulate_week()'s n simulated games for one matchup: win/loss/tie
  counts, average final score, and an approximate quarter-by-quarter
  scoring breakdown. Written by nfl_stats_db.persist_sim_game_summary_db(),
  read by /nfl/simulations via get_sim_game_summary_db() — same "written
  by a daily background job, never computed on a live request" reasoning
  as NflSimResult (see that model's own class docstring for the full
  rationale).

  'Approximate' quarter breakdown, not a real clock-based one: this
  simulator has no game-clock model at all (see nfl_game_simulator.py's
  module docstring) — each drive is bucketed into a quarter by DRIVE
  ORDER (a side's own drives split into four roughly-equal groups), not
  real elapsed time. Good for "how did scoring tend to build up," not
  precise enough to trust for anything that needs a real clock.

  Same upsert-overwrites-previous-day convention as NflSimResult (unique
  on season/week/game_id) — this is a rolling estimate for an unplayed
  week, re-computed daily, not a permanent record of a past result the
  way NflRecapWeek is."""
  __tablename__ = 'nfl_sim_games'
  id                  = db.Column(db.Integer, primary_key=True)
  season              = db.Column(db.Integer, nullable=False, index=True)
  week                = db.Column(db.Integer, nullable=False, index=True)
  game_id             = db.Column(db.String(20), nullable=False, index=True)
  home_team_id        = db.Column(db.String(20), nullable=False)
  away_team_id        = db.Column(db.String(20), nullable=False)
  n_sims              = db.Column(db.Integer, nullable=False)
  home_wins           = db.Column(db.Integer, nullable=False)
  away_wins           = db.Column(db.Integer, nullable=False)
  ties                = db.Column(db.Integer, nullable=False, default=0)
  home_avg_score      = db.Column(db.Float, nullable=False)
  away_avg_score      = db.Column(db.Float, nullable=False)
  quarter_scores_json = db.Column(db.Text)
  # Raw per-run (home_score - away_score) list — lets /nfl/simulations/
  # <game_id> draw a real margin histogram and compute an empirical
  # spread-cover probability (sim_math.cover_prob_empirical()) instead of
  # a normal approximation, same "store the raw data" reasoning as
  # NflSimResult.sim_draws_json.
  margins_json        = db.Column(db.Text)
  computed_at         = db.Column(db.DateTime(timezone=True),
                                   default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('season', 'week', 'game_id', name='uq_nfl_sim_game'),)


class NbaSimResult(db.Model):
  """NBA counterpart to NflSimResult — one player's simulated-fantasy-
  outcome summary for one upcoming NBA game, written by nba_game_
  simulator.simulate_slate() from a daily background job
  (_simulate_nba_slate(), see its cron registration below), never
  computed on a live request. Keyed by (game_date, player_id) rather
  than (season, week, player_id) — NBA plays nightly, not weekly, so
  "today's slate" is the natural rolling-estimate unit here (see
  nba_game_simulator.py's module docstring for what the simulation does
  and doesn't model, and nba_stats_db.persist_sim_results_db() for the
  upsert-overwrites-previous-run convention, same as NflSimResult's).

  No `position` column (NBA roster data in this app has no position
  field at all — see nba_roster_api.get_roster()'s docstring; /nba/
  simulations shows players ranked by sim_median rather than grouped
  into position slots the way /nfl/simulations does)."""
  __tablename__ = 'nba_sim_results'
  id              = db.Column(db.Integer, primary_key=True)
  game_date       = db.Column(db.String(10), nullable=False, index=True)
  game_id         = db.Column(db.String(20), nullable=False, index=True)
  team_id         = db.Column(db.String(20), nullable=False, index=True)
  opponent_id     = db.Column(db.String(20))
  player_id       = db.Column(db.String(20), nullable=False, index=True)
  player_name     = db.Column(db.String(80))
  n_draws         = db.Column(db.Integer, nullable=False)
  sim_min         = db.Column(db.Float, nullable=False)
  sim_median      = db.Column(db.Float, nullable=False)
  sim_max         = db.Column(db.Float, nullable=False)
  sim_mean        = db.Column(db.Float, nullable=False)
  sim_draws_json  = db.Column(db.Text)
  # {field: median/mean} across points/rebounds/assists/steals/blocks/
  # turnovers — see nba_game_simulator.simulate_matchup()'s 'sim_stats'
  # output. Lets /nba/simulations compare predicted stat lines, not just
  # fantasy points, against a Final game's real box score.
  sim_stats_json  = db.Column(db.Text)
  computed_at     = db.Column(db.DateTime(timezone=True),
                               default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('game_date', 'player_id', name='uq_nba_sim_result'),)


class NbaSimGame(db.Model):
  """Team-score-level companion to NbaSimResult's per-player rows — NBA
  counterpart to NflSimGame, one row per (game_date, game_id). Unlike
  NflSimGame's 'approximate' quarter breakdown (NFL's simulator has no
  real game-clock model), this simulator's periods ARE the real
  resampling unit (see nba_stats_db.get_simulator_quarter_pool_db()), so
  `period_scores_json` reflects actual simulated period-by-period
  scoring, not an order-based approximation."""
  __tablename__ = 'nba_sim_games'
  id                  = db.Column(db.Integer, primary_key=True)
  game_date           = db.Column(db.String(10), nullable=False, index=True)
  game_id             = db.Column(db.String(20), nullable=False, index=True)
  home_team_id        = db.Column(db.String(20), nullable=False)
  away_team_id        = db.Column(db.String(20), nullable=False)
  n_sims              = db.Column(db.Integer, nullable=False)
  home_wins           = db.Column(db.Integer, nullable=False)
  away_wins           = db.Column(db.Integer, nullable=False)
  ties                = db.Column(db.Integer, nullable=False, default=0)
  home_avg_score      = db.Column(db.Float, nullable=False)
  away_avg_score      = db.Column(db.Float, nullable=False)
  period_scores_json  = db.Column(db.Text)
  computed_at         = db.Column(db.DateTime(timezone=True),
                                   default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('game_date', 'game_id', name='uq_nba_sim_game'),)


class NflRosterSnapshot(db.Model):
  """DB-persisted cache of nfl_roster_api.get_skill_players(team_id) —
  that module already has its own 24h cache, but it's just a module-level
  dict, so it only helps repeat calls WITHIN one long-lived process (the
  real gunicorn app). Every separate `docker exec python3 -c` invocation
  (e.g. nfl_game_simulator.simulate_week() run standalone to backfill
  several weeks of simulations) starts with an empty cache and re-fetches
  every team live from ESPN, even within the same 24h window a DIFFERENT
  process already covered — confirmed live: this was the dominant cost of
  simulate_week() run standalone (roughly 18 minutes for one week's 32
  team lookups, almost entirely live ESPN round-trips). This table gives
  every caller, in every process, a shared cache underneath nfl_roster_
  api's own — see nfl_stats_db.get_or_fetch_roster_db().

  One row per (team_id, player_id) — see get_or_fetch_roster_db()'s
  docstring for why a stale snapshot is fully replaced, not merged, when
  refetched (a cut/traded player must disappear, not linger from an old
  row no later fetch happened to overwrite)."""
  __tablename__ = 'nfl_roster_snapshots'
  id          = db.Column(db.Integer, primary_key=True)
  team_id     = db.Column(db.String(20), nullable=False, index=True)
  player_id   = db.Column(db.String(20), nullable=False)
  player_name = db.Column(db.String(80), nullable=False)
  position    = db.Column(db.String(10))
  fetched_at  = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

  __table_args__ = (db.UniqueConstraint('team_id', 'player_id', name='uq_nfl_roster_snapshot'),)


# Schema setup (create_all, the ALTER TABLE migrations and the Setting seed
# below) runs at import in every gunicorn worker at once. Unserialized, a new
# table or column makes the losers fail with "already exists" / "duplicate
# column" and gunicorn exits. Hold an exclusive lock next to the DB until the
# seed is done so each worker sees the previous one's finished schema.
import fcntl
_schema_lock_fh = open(os.path.join(os.path.dirname(_DB_PATH), '.schema.lock'), 'w')
fcntl.flock(_schema_lock_fh.fileno(), fcntl.LOCK_EX)

# Create tables for any new models on first run
with app.app_context():
  db.create_all()

def ensure_column_exists():
  with app.app_context():
    inspector = inspect(db.engine)

    def _add(table, col, col_type):
      existing = [c['name'] for c in inspector.get_columns(table)]
      if col not in existing:
        with db.engine.begin() as conn:
          conn.execute(text(f'ALTER TABLE {table} ADD COLUMN {col} {col_type}'))

    _add('open_bet',    'eventstart',   'DATETIME DEFAULT NULL')
    _add('closed_bet',  'eventstart',   'DATETIME DEFAULT NULL')
    _add('open_bet',    'notes',        'TEXT DEFAULT NULL')
    _add('closed_bet',  'notes',        'TEXT DEFAULT NULL')
    _add('closed_bet',  'closing_line', 'FLOAT DEFAULT NULL')
    _add('open_bet',    'game_key',     'TEXT DEFAULT NULL')
    _add('open_bet',    'bet_side',     'TEXT DEFAULT NULL')
    _add('game_predictions', 'wind_mph',          'FLOAT DEFAULT NULL')
    _add('game_predictions', 'wind_dir',          'TEXT DEFAULT NULL')
    _add('game_predictions', 'edge_grade',        'TEXT DEFAULT NULL')
    _add('game_predictions', 'edge_pct',          'FLOAT DEFAULT NULL')
    _add('game_predictions', 'composite_score',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'opening_home_odds', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'opening_away_odds', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'closing_home_odds', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'closing_away_odds', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'pick_clv',          'FLOAT DEFAULT NULL')
    _add('game_predictions', 'pick_roi',          'FLOAT DEFAULT NULL')
    _add('game_predictions', 'daily_rank',        'INTEGER DEFAULT NULL')
    _add('game_predictions', 'movement_profile',  'TEXT DEFAULT NULL')
    _add('game_predictions', 'movement_pct',      'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_movement_profile', 'TEXT DEFAULT NULL')
    _add('game_predictions', 'spread_movement_pct',     'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_movement_profile',  'TEXT DEFAULT NULL')
    _add('game_predictions', 'total_movement_pct',      'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_open',       'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_close',      'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_open',        'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_close',       'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_pick_line',  'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_cover_prob', 'FLOAT DEFAULT NULL')
    _add('game_predictions', 'spread_home_price', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'spread_away_price', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'spread_covered',    'BOOLEAN DEFAULT NULL')
    _add('game_predictions', 'spread_pick_roi',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_pick_line',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_proj',        'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_over_prob',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_over_price',  'INTEGER DEFAULT NULL')
    _add('game_predictions', 'total_under_price', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'total_actual',      'INTEGER DEFAULT NULL')
    _add('game_predictions', 'total_went_over',   'BOOLEAN DEFAULT NULL')
    _add('game_predictions', 'total_pick_roi',    'FLOAT DEFAULT NULL')
    _add('game_predictions', 'total_inputs_json', 'TEXT DEFAULT NULL')
    _add('setting',          'discord_webhook_url', 'TEXT DEFAULT NULL')
    _add('setting',          'favorite_teams_json', 'TEXT DEFAULT NULL')
    _add('setting',          'show_lines',          'BOOLEAN DEFAULT 1')
    _add('setting',          'discord_channels_json', 'TEXT DEFAULT NULL')
    _add('setting',          'alert_prefs_json',    'TEXT DEFAULT NULL')
    _add('setting',          'matchup_damping',     'FLOAT DEFAULT 0.4')
    _add('closed_bet',       'cashout_amount',     'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'team_name',          'TEXT DEFAULT NULL')
    _add('team_game_stats',  'opponent_name',      'TEXT DEFAULT NULL')
    _add('team_game_stats',  'fpts_allowed_qb',    'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'fpts_allowed_rb',    'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'fpts_allowed_rec',   'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'long_plays_allowed',    'INTEGER DEFAULT NULL')
    _add('team_game_stats',  'redzone_trips_allowed', 'INTEGER DEFAULT NULL')
    _add('team_game_stats',  'redzone_tds_allowed',   'INTEGER DEFAULT NULL')
    _add('team_game_stats',  'weather_temp',        'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'weather_wind_mph',    'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'weather_precip_pct',  'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'fga',                 'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'oreb',                'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'tov',                 'FLOAT DEFAULT NULL')
    _add('team_game_stats',  'fta',                 'FLOAT DEFAULT NULL')
    _add('player_game_stats', 'position',          'TEXT DEFAULT NULL')
    _add('player_game_stats', 'stats_json',        'TEXT DEFAULT NULL')
    _add('game_predictions', 'blended_spread_cover_prob', 'FLOAT DEFAULT NULL')
    _add('game_predictions', 'blended_spread_covered',    'BOOLEAN DEFAULT NULL')
    _add('game_predictions', 'blended_spread_pick_roi',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'blended_total_proj',        'FLOAT DEFAULT NULL')
    _add('game_predictions', 'blended_total_over_prob',   'FLOAT DEFAULT NULL')
    _add('game_predictions', 'blended_total_went_over',   'BOOLEAN DEFAULT NULL')
    _add('game_predictions', 'blended_total_pick_roi',    'FLOAT DEFAULT NULL')
    _add('nfl_plays', 'end_down',             'INTEGER DEFAULT NULL')
    _add('nfl_plays', 'end_distance',         'INTEGER DEFAULT NULL')
    _add('nfl_plays', 'end_yards_to_endzone', 'INTEGER DEFAULT NULL')
    _add('nfl_plays', 'end_team_id',          'TEXT DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_median_salary',        'INTEGER DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_median_actual',        'FLOAT DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_median_players_json',  'TEXT DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_ceiling_salary',       'INTEGER DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_ceiling_actual',       'FLOAT DEFAULT NULL')
    _add('nfl_recap_weeks', 'sim_ceiling_players_json', 'TEXT DEFAULT NULL')
    _add('nfl_recap_weeks', 'top_players_json',          'TEXT DEFAULT NULL')
    _add('nfl_recap_weeks', 'top_players_by_position_json', 'TEXT DEFAULT NULL')
    _add('nfl_recap_weeks', 'comparison_lineup_scores_json', 'TEXT DEFAULT NULL')
    _add('nfl_sim_results', 'sim_stats_json', 'TEXT DEFAULT NULL')
    _add('nfl_sim_games', 'margins_json', 'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_market',    'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_side',      'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_abbr',      'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_label',     'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_edge',      'FLOAT DEFAULT NULL')
    _add('game_predictions', 'rec_kelly',     'FLOAT DEFAULT NULL')
    _add('game_predictions', 'rec_amer_odds', 'INTEGER DEFAULT NULL')
    _add('game_predictions', 'rec_ev_pct',    'FLOAT DEFAULT NULL')
    _add('game_predictions', 'rec_pick_rank', 'TEXT DEFAULT NULL')
    _add('game_predictions', 'rec_pips',      'INTEGER DEFAULT NULL')
    _add('game_predictions', 'model_raw_prob', 'FLOAT DEFAULT NULL')

    # "Last N games for this team" lookups (nfl_stats_db._recent_team_game_rows)
    # sort a team's whole history without these: ~550ms -> ~6ms per 32-team page.
    with db.engine.begin() as conn:
      conn.execute(text('CREATE INDEX IF NOT EXISTS ix_pgs_team_sport_date '
                        'ON player_game_stats (team_id, sport, game_date)'))
      conn.execute(text('CREATE INDEX IF NOT EXISTS ix_pgs_opp_sport_date '
                        'ON player_game_stats (opponent_id, sport, game_date)'))

    # Paper picks were removed; drop any leftover rows so they don't resurface
    # as $0 real bets. The is_paper column itself is left in place (SQLite,
    # defaulted, harmless).
    for table in ('open_bet', 'closed_bet'):
      if 'is_paper' in [c['name'] for c in inspector.get_columns(table)]:
        with db.engine.begin() as conn:
          conn.execute(text(f'DELETE FROM {table} WHERE is_paper = 1'))

# Migrations must run before any Setting.query access
ensure_column_exists()

with app.app_context():
  if not Setting.query.first():
    db.session.add(Setting(bankroll=50, percent_bankroll=0.25))
    db.session.commit()

_schema_lock_fh.close()  # releases the schema lock


def _vig_free_implied(home_odds, away_odds):
    """Vig-free implied probabilities from American odds. Returns (home, away) or (None, None)."""
    try:
        def _raw(o):
            o = int(o)
            return 100 / (100 + o) if o > 0 else (-o) / (-o + 100)
        h, a = _raw(home_odds), _raw(away_odds)
        t = h + a
        return h / t, a / t
    except Exception:
        return None, None


def _pick_edge_pct(home_prob, home_odds, away_odds):
    """Model pick edge vs vig-free market implied. Returns edge_pct or None."""
    if home_prob is None or not home_odds or not away_odds:
        return None
    fav_home  = home_prob >= 0.5
    pick_prob = home_prob if fav_home else 1.0 - home_prob
    vf_h, vf_a = _vig_free_implied(home_odds, away_odds)
    if vf_h is None:
        return None
    return round((pick_prob - (vf_h if fav_home else vf_a)) * 100, 1)


def _line_move_pct(home_prob, current_home_odds, current_away_odds,
                   opening_home_odds, opening_away_odds):
    """Opening → current implied prob shift on the model pick side.
    Positive = market moved toward our pick (sharp agreement). Returns None if missing data."""
    if not all([home_prob, current_home_odds, current_away_odds,
                opening_home_odds, opening_away_odds]):
        return None
    fav_home = home_prob >= 0.5
    vf_curr_h, vf_curr_a = _vig_free_implied(current_home_odds, current_away_odds)
    vf_open_h, vf_open_a = _vig_free_implied(opening_home_odds, opening_away_odds)
    if not vf_curr_h or not vf_open_h:
        return None
    curr = vf_curr_h if fav_home else vf_curr_a
    opn  = vf_open_h if fav_home else vf_open_a
    return round((curr - opn) * 100, 2)


def _consensus_bucket_from_pairs(pairs, fav_home):
    """Fraction of significant-factor weight aligned with pick → bucket label,
    given an already-parsed [(label, contrib), ...] list. Shared by
    _consensus_bucket (moneyline, raw factors_json) and the spread omen
    score (spread_model.weighted_factors' reweighted rows)."""
    try:
        sig = [(l, c) for l, c in (pairs or []) if abs(c) > 0.03]
        if sig:
            tw = sum(abs(c) for _, c in sig)
            aw = sum(abs(c) for _, c in sig if (c > 0) == fav_home)
            r  = aw / tw
            if   r < 0.20: return '0–20%'
            elif r < 0.40: return '20–40%'
            elif r < 0.60: return '40–60%'
            elif r < 0.80: return '60–80%'
            else:          return '80–100%'
    except Exception:
        pass
    return '40–60%'


def _consensus_bucket(factors_json, fav_home):
    """Fraction of significant-factor weight aligned with pick → bucket label."""
    try:
        pairs = json.loads(factors_json or '[]')
    except Exception:
        pairs = []
    return _consensus_bucket_from_pairs(pairs, fav_home)


# ── Grade-conditional probability calibration ────────────────────────────────
# Second-stage calibration layer applied AFTER the composite grade is known.
# The global Platt scaler in mlb_model.py corrects overall probability scale.
# This layer corrects for the residual per-grade bias: e.g. if grade-A picks
# actually win at 71% when the model says 58%, we lift those probabilities
# before they reach Kelly so bet sizing reflects the empirical win rate.
#
# Stored as logit-space additive corrections so the adjustment is symmetric
# and doesn't push probabilities past 0/1.
# Applied with 60% shrinkage × sample-size credibility (full at n ≥ 50).

_CONS_CALIB: dict = {}   # {sport: {consensus bucket -> logit-space correction}}
_CONS_CALIB_LOCK = threading.Lock()


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))


def _safe_logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def _consensus_adjusted_prob(pick_prob, factors_json, fav_home, sport='MLB'):
    """Apply consensus-bucket calibration correction to model pick probability.
    Namespaced per sport — _CONS_CALIB used to be a single flat dict shared
    across every sport's calibration pass, so whichever sport recomputed
    last silently overwrote every other sport's corrections for any bucket
    label they shared (the bucket strings like '40–60%' are literal-identical
    across sports)."""
    ck = _consensus_bucket(factors_json, fav_home)
    with _CONS_CALIB_LOCK:
        correction = _CONS_CALIB.get(sport, {}).get(ck, 0.0)
    if correction == 0.0:
        return pick_prob
    return _sigmoid(_safe_logit(pick_prob) + correction)


def _recompute_consensus_calibration(sport='MLB'):
    """
    Fit per-consensus-bucket logit-space probability corrections from resolved predictions.

    Measures the gap between model's average pick probability and actual win rate
    within each factor-consensus bucket, then stores a shrunk logit correction.
    Called at startup and after each nightly outcome resolution.
    """
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_odds.isnot(None),
            GamePrediction.away_odds.isnot(None),
        ).all()

    cons_data: dict = {k: [] for k in ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%']}
    for p in resolved:
        fav_home  = (p.home_prob or 0.5) >= 0.5
        pick_prob = p.home_prob if fav_home else 1.0 - p.home_prob
        model_won = fav_home == bool(p.home_won)
        ck = _consensus_bucket(p.factors_json, fav_home)
        cons_data[ck].append((pick_prob, model_won))

    SHRINKAGE = 0.60
    MIN_N     = 15
    new_calib = {}

    for ck, records in cons_data.items():
        n = len(records)
        if n < MIN_N:
            continue
        avg_model = sum(p for p, _ in records) / n
        actual_wr = sum(1 for _, w in records if w) / n
        raw_corr  = _safe_logit(actual_wr) - _safe_logit(avg_model)
        alpha     = min(n / 50.0, 1.0)
        correction = raw_corr * SHRINKAGE * alpha
        new_calib[ck] = round(correction, 5)
        print(
            f'[cons-calib] {sport} cons {ck}: model={avg_model:.1%} '
            f'actual={actual_wr:.1%} raw_corr={raw_corr:+.3f} '
            f'applied={correction:+.3f} (n={n})',
            flush=True,
        )

    with _CONS_CALIB_LOCK:
        _CONS_CALIB[sport] = new_calib
    _save_calib_snapshot('cons_calib', sport, new_calib)


# ── Cross-sport confidence blend + tier calibration ─────────────────────────
# MLB's ML chip already blends its model probability with a omen-score
# rank-bucket win rate (see mlb_schedule's final_home_prob stamping) — this
# section brings the same "don't just trust the raw model number, temper it
# with what actually happened historically at this confidence level" idea to
# every other sport, and makes the chip's high/medium/low tier cutoffs
# self-tuning per sport instead of a flat guessed number. Both recompute on
# the same cadence as every other calibration pass in this file
# (_recompute_all_calibration, called at startup and on every finalized-game
# check/nightly resolve for every sport) — no manual re-tuning needed as
# results accumulate.
_PROB_CALIB_BANDS = [
    (50, 52), (52, 54), (54, 56), (56, 58), (58, 60),
    (60, 65), (65, 70), (70, 75), (75, 100.0001),
]
_PROB_CALIBRATION = {}   # {sport: {'50-52%': {'n': int, 'wr': float}, ...}} — namespaced per sport
_PROB_CALIB_LOCK = threading.Lock()

_CONFIDENCE_TIERS = {}   # {sport: {'high': pct, 'medium': pct, 'pips': [p1..p5], 'n': int}}
_CONFIDENCE_TIERS_LOCK = threading.Lock()
# Used until a sport has enough resolved games for its own tiers (or forever,
# for a sport that never accumulates enough) — the original flat guess this
# whole mechanism replaced.
_DEFAULT_CONFIDENCE_TIERS = {'high': 65.0, 'medium': 55.0, 'pips': [54, 58, 62, 68, 75]}


def _prob_calib_band(pct):
    for lo, hi in _PROB_CALIB_BANDS:
        if lo <= pct < hi:
            return f'{lo}-{int(hi) if hi < 100 else 100}%'
    return None


def _recompute_prob_calibration(sport):
    """Historical win rate per model-confidence band (e.g. '60-65%'), from
    this sport's own resolved games only. Feeds _stamp_confidence_blend
    (the non-MLB equivalent of MLB's rank-bucket blend) and
    _recompute_confidence_tiers below."""
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
        ).all()

    bands = {}
    for p in resolved:
        if p.home_prob is None:
            continue
        fav_home = p.home_prob >= 0.5
        pick_prob_pct = (p.home_prob if fav_home else 1 - p.home_prob) * 100
        band = _prob_calib_band(pick_prob_pct)
        if not band:
            continue
        bands.setdefault(band, []).append(fav_home == bool(p.home_won))

    MIN_N = 15
    stats = {band: {'n': len(results), 'wr': round(100 * sum(results) / len(results), 1)}
             for band, results in bands.items() if len(results) >= MIN_N}

    with _PROB_CALIB_LOCK:
        _PROB_CALIBRATION[sport] = stats
    _save_calib_snapshot('prob_calibration', sport, stats)
    print(f'[prob-calibration] {sport} recomputed from {len(resolved)} games: {stats}', flush=True)


def _stamp_confidence_blend(schedule, sport):
    """Non-MLB equivalent of mlb_schedule's final_home_prob stamping: blends
    each Preview/Live game's raw model probability with this sport's own
    empirical win rate for that confidence band (_recompute_prob_calibration),
    60% model / 40% band win rate, and stamps the result onto
    game['model']['final_home_prob']/'final_away_prob'. _market_chips.html's
    ML chip and _best_market_pick both already prefer final_home_prob over
    the raw model prob when it's present, so this is the only change needed
    to make their confidence/edge numbers reflect the blend. No-ops (leaves
    the raw prob as the effective value) wherever a band has no calibration
    data yet."""
    bands = _PROB_CALIBRATION.get(sport) or {}
    if not bands:
        return
    for day in (schedule or []):
        for game in day.get('games', []):
            if game.get('status') == 'Final':
                continue
            model = game.get('model')
            if not model or model.get('home_prob') is None:
                continue
            hp = model['home_prob']
            fav_home = hp >= 0.5
            pick_prob = hp if fav_home else 1 - hp
            bkt = bands.get(_prob_calib_band(pick_prob * 100) or '')
            if not bkt:
                continue
            final = 0.6 * pick_prob + 0.4 * (bkt['wr'] / 100.0)
            model['final_home_prob'] = round(final if fav_home else 1 - final, 4)
            model['final_away_prob'] = round(final if not fav_home else 1 - final, 4)


def _stamp_movement(schedule, sport):
    """Classifies and stamps all three markets' line-movement categories
    onto each game for display and for _best_market_pick to read.

    ML: MLB's _mlb_candidates classifies+applies line movement inline itself
    (it builds its own candidate probability from scratch); every other
    sport instead goes through _best_market_pick, which — like the ML chip
    in _market_chips.html — already prefers game['model']['final_home_prob']
    over the raw model prob when present. So the ML integration here stamps
    game['movement_profile']/'movement_pct' for display, and if it carries a
    calibrated correction (see _movement_adjusted_prob), folds it into
    final_home_prob/final_away_prob the same way _stamp_confidence_blend
    does — no changes needed to _best_market_pick or the chip template
    itself for ML, they pick this up automatically. Call after
    _stamp_confidence_blend so the correction chains onto its blended prob,
    the same order MLB applies consensus-then-movement in _mlb_candidates.

    Spread: called for every sport including MLB (unlike ML, MLB has no
    separate spread pick engine — _best_market_pick handles spread for all
    6 sports). This has no final_*-style indirection, so it only
    classifies+stores game['spread_movement_profile'] for display;
    _best_market_pick applies the actual correction itself, inline, where
    it computes pick_prob (see _spread_movement_adjusted_prob)."""
    import odds_history as _oh_mv
    import odds_api as _oa
    odds_sport_key = _oa.SPORT_KEYS.get(sport.lower(), sport.lower())
    for day in (schedule or []):
        for game in day.get('games', []):
            if game.get('status') == 'Final':
                continue
            home_name = (game.get('home') or {}).get('name', '')
            away_name = (game.get('away') or {}).get('name', '')
            model = game.get('model')
            if not model or model.get('home_prob') is None or not home_name or not away_name:
                continue
            hp = model['final_home_prob'] if 'final_home_prob' in model else model['home_prob']
            fav_home = hp >= 0.5
            game_start = None
            utc_raw = game.get('game_time_utc', '')
            if utc_raw:
                try:
                    game_start = datetime.fromisoformat(utc_raw.replace('Z', '+00:00'))
                except Exception:
                    pass
            profile, pct = _oh_mv.classify_movement(odds_sport_key, home_name, away_name, fav_home, game_start)
            game['movement_profile'] = profile
            game['movement_pct'] = pct
            if profile:
                pick_prob = hp if fav_home else 1.0 - hp
                adj_prob  = _movement_adjusted_prob(pick_prob, profile, sport)
                if adj_prob != pick_prob:
                    model['final_home_prob'] = round(adj_prob if fav_home else 1.0 - adj_prob, 4)
                    model['final_away_prob'] = round(adj_prob if not fav_home else 1.0 - adj_prob, 4)

            # Spread/total have no final_*-style indirection for
            # _best_market_pick to pick up automatically (it computes their
            # pick_prob itself, inline, from spread_model/total_model at
            # call time) — so this only classifies+stores the profile for
            # display and for _best_market_pick to read; the actual
            # probability correction is applied there, not here. Pick side
            # is recomputed the same way _best_market_pick derives it
            # (spread_model.cover_prob vs the vig-free price / _total_over_prob >= 0.5) so the
            # classified direction ('_for'/'_against') matches whichever
            # side actually gets bet.
            odds = game.get('odds') or {}
            factors = model.get('factors')
            home_spread = odds.get('home_spread')
            home_cover = _effective_spread_cover_prob(sport, model, factors, home_spread)
            if home_cover is not None:
                vf_h, _ = _vig_free_implied(odds.get('home_spread_price'), odds.get('away_spread_price'))
                sp_profile, sp_pct = _oh_mv.classify_spread_movement(
                    odds_sport_key, home_name, away_name,
                    home_cover >= (vf_h if vf_h is not None else 0.5), game_start)
                game['spread_movement_profile'] = sp_profile
                game['spread_movement_pct'] = sp_pct


_DOW_LABELS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def _dow_label(date_str):
  """'Mon'..'Sun' for a 'YYYY-MM-DD' date string, or None if unparseable."""
  try:
    return _DOW_LABELS[datetime.strptime(date_str, '%Y-%m-%d').weekday()]
  except (TypeError, ValueError):
    return None


def _stamp_dow(schedule, sport):
  """Day-of-week ML correction — same idea and same chain position as
  _stamp_movement (runs after it, so it corrects whatever final_home_prob
  movement already produced), but no classification step is needed: unlike
  movement profile, the weekday is just read off the game's own date, not
  derived from accumulating odds-snapshot history. See _dow_adjusted_prob
  for the correction itself; game['dow'] is also stamped here for display
  and for _best_market_pick's spread section to read."""
  for day in (schedule or []):
    wd = _dow_label(day.get('date'))
    if not wd:
      continue
    for game in day.get('games', []):
      if game.get('status') == 'Final':
        continue
      game['dow'] = wd
      model = game.get('model')
      if not model or model.get('home_prob') is None:
        continue
      hp = model['final_home_prob'] if 'final_home_prob' in model else model['home_prob']
      fav_home = hp >= 0.5
      pick_prob = hp if fav_home else 1.0 - hp
      adj_prob = _dow_adjusted_prob(pick_prob, wd, sport)
      if adj_prob != pick_prob:
        model['final_home_prob'] = round(adj_prob if fav_home else 1.0 - adj_prob, 4)
        model['final_away_prob'] = round(adj_prob if not fav_home else 1.0 - adj_prob, 4)


def _historical_confidence_values(sport):
    """Every resolved game's blended confidence value (0-100), using
    whichever blend that sport's schedule route actually applies at render
    time, so the tier cutoffs derived from this distribution match what's
    actually displayed:
      - MLB: 0.6*consensus-adjusted prob + 0.4*omen-score rank-bucket win
        rate — mirrors mlb_schedule's own final_home_prob stamping exactly.
      - Every other sport: 0.6*raw model prob + 0.4*this-sport's-own
        confidence-band win rate (_recompute_prob_calibration) — MLB's
        richer omen-score/rank pipeline doesn't exist for these sports.
    """
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
        ).all()

    vals = []
    if sport == 'MLB':
        for p in resolved:
            if p.home_prob is None or not p.daily_rank:
                continue
            fav_home = p.home_prob >= 0.5
            pick_prob = p.home_prob if fav_home else 1 - p.home_prob
            adj = _consensus_adjusted_prob(pick_prob, p.factors_json, fav_home, sport='MLB')
            bkt = _UNIFIED_RANK_STATS.get('MLB', {}).get(_unified_rank_bucket(p.daily_rank) or '')
            final = (0.6 * adj + 0.4 * (bkt['wr'] / 100.0)) if bkt else adj
            vals.append(final * 100)
    else:
        bands = _PROB_CALIBRATION.get(sport) or {}
        for p in resolved:
            if p.home_prob is None:
                continue
            fav_home = p.home_prob >= 0.5
            pick_prob = p.home_prob if fav_home else 1 - p.home_prob
            bkt = bands.get(_prob_calib_band(pick_prob * 100) or '')
            final = (0.6 * pick_prob + 0.4 * (bkt['wr'] / 100.0)) if bkt else pick_prob
            vals.append(final * 100)
    return vals


def _recompute_confidence_tiers(sport):
    """Percentile-based high/medium/low cutoffs for the ML confidence chip,
    derived from this sport's own actual distribution of blended confidence
    instead of a flat guessed number — an investigation into MLB found a
    flat 65% 'high' cutoff was mathematically unreachable by any of 1,027
    historical games once the blend was applied (max ever seen: 64.0%).
    High = roughly this sport's own top 15% most-confident historical
    picks; medium = top ~60%. Needs a minimum sample before overriding
    _DEFAULT_CONFIDENCE_TIERS so an early/thin sport doesn't get a
    single-digit-n percentile as its permanent cutoff."""
    vals = sorted(_historical_confidence_values(sport))
    n = len(vals)
    MIN_N = 40
    if n < MIN_N:
        return

    def _pct(p):
        return vals[min(int(n * p / 100), n - 1)]

    tiers = {
        'high':   round(_pct(85), 1),
        'medium': round(_pct(40), 1),
        'pips':   [round(_pct(p), 1) for p in (35, 55, 70, 83, 95)],
        'n': n,
        'computed_at': datetime.now(timezone.utc).isoformat(),
    }
    with _CONFIDENCE_TIERS_LOCK:
        _CONFIDENCE_TIERS[sport] = tiers
    _save_calib_snapshot('confidence_tiers', sport, tiers)
    print(f'[confidence-tiers] {sport} recomputed from {n} games: '
          f'high>={tiers["high"]} medium>={tiers["medium"]}', flush=True)


def _confidence_tiers(sport):
    return _CONFIDENCE_TIERS.get(sport) or _DEFAULT_CONFIDENCE_TIERS


app.jinja_env.globals['confidence_tiers'] = _confidence_tiers


def _confidence_pips(sport, market, pick_prob):
    """1-6 pip count for a pick's model confidence, same bucketing
    _market_chips.html's mc_*_conf_pips does inline per-market — shared
    here so Python-side pick lists (Tonight's Picks / _edge_recommendations)
    can show the same pips without duplicating the per-sport percentile
    tiers in two places. `pick_prob` is the probability of the SIDE
    actually picked (already >= 0.5), matching what each market's chip
    passes in. Returns None if pick_prob is None."""
    if pick_prob is None:
        return None
    conf = max(pick_prob, 1 - pick_prob) * 100
    tiers = {'ml': _confidence_tiers, 'spread': _spread_confidence_tiers}[market](sport)
    pips = tiers.get('pips') or []
    if len(pips) < 5:
        return None
    if conf >= pips[4]: return 6
    if conf >= pips[3]: return 5
    if conf >= pips[2]: return 4
    if conf >= pips[1]: return 3
    if conf >= pips[0]: return 2
    return 1


# ── Spread chip confidence tiers ─────────────────────────────────────────────
# Same idea as the ML confidence tiers above, applied to the Spread chip's
# confidence metric — which is predicted-margin magnitude in points, not a
# probability (spread_model.predict_margin), so it gets its own percentile
# scale in point units rather than reusing _CONFIDENCE_TIERS's 0-100% scale.
# Only meaningful for spread_model.VALIDATED_SPORTS (empty since 2026-11-10) — every other
# sport's chip is forced to the 'unproven' tier regardless of these numbers
# (see _market_chips.html), so there's no point computing real thresholds
# for a sport whose tier the template overrides unconditionally.
_SPREAD_CONFIDENCE_TIERS = {}
_SPREAD_CONFIDENCE_TIERS_LOCK = threading.Lock()
_DEFAULT_SPREAD_CONFIDENCE_TIERS = {'high': 6.0, 'medium': 3.0, 'pips': [1.5, 3, 5, 7, 9]}


def _recompute_spread_confidence_tiers(sport):
    """Percentile-based high/medium/low point-magnitude cutoffs for the
    Spread chip, from this sport's own resolved games — replays
    spread_model.predict_margin() over each game's stored factors_json,
    the same call the live chip makes, so the tiers match what's actually
    displayed. No-ops for unvalidated sports (see module docstring above)."""
    if sport not in spread_model.VALIDATED_SPORTS:
        return

    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.factors_json.isnot(None),
        ).all()

    vals = []
    for p in resolved:
        try:
            factors = json.loads(p.factors_json or '[]')
        except (TypeError, ValueError):
            continue
        if not factors:
            continue
        margin = spread_model.predict_margin(sport, factors)
        if margin is not None:
            vals.append(abs(margin))

    MIN_N = 40
    n = len(vals)
    if n < MIN_N:
        return

    vals.sort()

    def _pct(p):
        return vals[min(int(n * p / 100), n - 1)]

    tiers = {
        'high':   round(_pct(85), 2),
        'medium': round(_pct(40), 2),
        'pips':   [round(_pct(p), 2) for p in (35, 55, 70, 83, 95)],
        'n': n,
        'computed_at': datetime.now(timezone.utc).isoformat(),
    }
    with _SPREAD_CONFIDENCE_TIERS_LOCK:
        _SPREAD_CONFIDENCE_TIERS[sport] = tiers
    _save_calib_snapshot('spread_confidence_tiers', sport, tiers)
    print(f'[spread-confidence-tiers] {sport} recomputed from {n} games: '
          f'high>={tiers["high"]}pts medium>={tiers["medium"]}pts', flush=True)


def _spread_confidence_tiers(sport):
    return _SPREAD_CONFIDENCE_TIERS.get(sport) or _DEFAULT_SPREAD_CONFIDENCE_TIERS


app.jinja_env.globals['spread_confidence_tiers'] = _spread_confidence_tiers



# ── Omen Score weight cache ──────────────────────────────────────────────────
# Prior weights (fixed starting point before history accumulates).
# Blend toward empirical ROI-derived weights as resolved game count grows.
# Weights: 50% consensus · 25% edge zone · 15% fav/dog · 10% calibration
_PRIOR_CONS   = {'0–20%': 0.20, '20–40%': 0.35, '40–60%': 0.50,
                 '60–80%': 0.65, '80–100%': 1.00}
_PRIOR_EDGE   = {'< -6%': 0.70, '-6 to -2%': 0.05, '-2 to +5%': 0.75,
                 '+5 to +10%': 1.00, '> +10%': 0.40}
# Fav/Dog: 239-game data shows Fav +3.8% ROI / 60.7% WR vs Dog −9.0% / 43.8%.
# Our dog picks tend to be contrarian — market has it right more often.
_PRIOR_FAVDOG = {'Fav': 0.65, 'Dog': 0.25}
# Calibration bucket priors: neutral 0.5 except known danger zones.
# 56-58% is a consistent danger zone (−17.9% ROI, n=27); 65-70% overconfidence trap.
_PRIOR_CALIB  = {
    '50–52%': 0.40, '52–54%': 0.55, '54–56%': 0.60,
    '56–58%': 0.20, '58–60%': 0.70, '60–65%': 0.60,
    '65–70%': 0.30, '70–75%': 0.50,
}

def _default_omen_weights():
    return {
        'cons':   dict(_PRIOR_CONS),
        'edge':   dict(_PRIOR_EDGE),
        'favdog': dict(_PRIOR_FAVDOG),
        'calib':  dict(_PRIOR_CALIB),
        'n': 0,
        'baseline_roi': 0.0,
        'computed_at': None,
    }


# {sport: {...}} — used to be one flat dict shared across every sport's
# calibration pass, so whichever sport's _recompute_omen_weights ran last
# in the calibration loop silently overwrote every other sport's weights.
_OMEN_WEIGHTS = {}
_OMEN_LOCK = threading.Lock()


# Where the live-recomputed team-bias dict is persisted so offline scripts
# (backfill_2026.py) can pick up the latest snapshot without triggering a
# live recompute themselves. Written every time _recompute_team_bias() runs
# in this (the real app) process — i.e. at most once per nightly resolve /
# daily pick generation, not once per backfill invocation.
# Must match mlb_model.py's _TEAM_BIAS_SNAPSHOT_PATH (both read/write the same
# file) — lives in DB_PATH's directory so it survives deploys/rebuilds; see
# that module's comment, and market_edge_calibration.py for the same fix
# applied to the market-edge shrink snapshot.
_TEAM_BIAS_SNAPSHOT_PATH = os.path.join(
    os.path.dirname(_DB_PATH), 'team_bias_snapshot.json')


def _save_team_bias_snapshot(sport, bias):
    try:
        payload = {}
        if os.path.exists(_TEAM_BIAS_SNAPSHOT_PATH):
            try:
                with open(_TEAM_BIAS_SNAPSHOT_PATH) as f:
                    payload = json.load(f)
            except Exception:
                payload = {}
        payload[sport] = {
            'bias': bias,
            'computed_at': datetime.now(timezone.utc).isoformat(),
        }
        with open(_TEAM_BIAS_SNAPSHOT_PATH, 'w') as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print(f'[team-bias] failed to write snapshot: {e}', flush=True)


# ── Generic calibration-snapshot persistence ─────────────────────────────────
# The dozen or so other in-memory-only calibration globals below (_OMEN_
# WEIGHTS, _MOVEMENT_WEIGHTS, _PROB_CALIBRATION, _CONFIDENCE_TIERS, etc.)
# used to exist purely in process memory — correct only after
# _recompute_all_calibration() re-scanned every resolved GamePrediction for
# every sport, which _start_cache_warmer() ran synchronously at startup so
# the first page load wouldn't see default/empty values. That scan is what
# made boot (and therefore the first real requests, sharing the same
# process/GIL) slow. Same fix as _save_team_bias_snapshot above, generalized:
# persist each dict's last computed value to its own small JSON file under
# data/calibration_snapshots/, and load those (plain file reads, milliseconds)
# at startup instead of recomputing live — _load_all_calibration_snapshots()
# below. The real recompute still runs, just moved to the background warm
# cycle/hourly cron, same as it always has for every *subsequent* refresh.
_CALIB_SNAPSHOT_DIR = os.path.join(os.path.dirname(_DB_PATH), 'calibration_snapshots')


def _save_calib_snapshot(name, sport, data):
    try:
        os.makedirs(_CALIB_SNAPSHOT_DIR, exist_ok=True)
        path = os.path.join(_CALIB_SNAPSHOT_DIR, f'{name}.json')
        payload = {}
        if os.path.exists(path):
            try:
                with open(path) as f:
                    payload = json.load(f)
            except Exception:
                payload = {}
        payload[sport] = data
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f)
        os.replace(tmp, path)  # atomic — concurrent workers never see a half-written file
    except Exception as e:
        print(f'[calib-snapshot] failed to write {name}/{sport}: {e}', flush=True)


def _load_calib_snapshot(name):
    """{sport: data} previously saved by _save_calib_snapshot(name, ...), or
    {} if nothing's been persisted yet (first-ever boot)."""
    try:
        with open(os.path.join(_CALIB_SNAPSHOT_DIR, f'{name}.json')) as f:
            return json.load(f)
    except Exception:
        return {}


def _recompute_team_bias(sport='MLB'):
    """Auto-recalibrate per-team historical bias offsets from all resolved games.

    Replaces the hardcoded _TEAM_BIAS dict in mlb_model with dynamically
    derived values — same 30% shrinkage, same 'positive = model underestimates
    this team' convention — but computed from current resolved data rather than
    a manually-locked snapshot.

    Also persists the result to _TEAM_BIAS_SNAPSHOT_PATH so that offline
    scripts (backfill_2026.py) can load a recent, stable snapshot instead of
    recomputing live from whatever's in the DB at the moment they happen to
    run — recomputing live on every backfill run made the bias term (and
    therefore every historical factors_json) a moving target that changed
    based on when you reran the backfill, not on anything that happened by
    each game's date. This function itself still recomputes live — that's
    correct, since it's only called from the real app on a fixed cadence
    (startup, nightly outcome resolution, daily pick generation) — it's only
    backfill's ad hoc reruns that needed to stop triggering it.

    Context: _TEAM_BIAS was last manually recalibrated 2026-06-08. After that
    date, games are genuinely out-of-sample relative to those bias values. An
    out-of-sample test showed +0.1 correlation on in-sample data dropping to
    ~0.003 on the clean held-out post-recalibration window — suggesting the
    manually-derived values carry in-sample inflation. Auto-recalibrating nightly
    on the full running dataset keeps the corrections fresh and reduces the gap
    between fitting window and current games.

    Credibility blend: alpha = min(n_team / 150, 1.0) — more conservative than
    trust-weight buckets (n/50) since team-level tendencies should be stable
    across multiple seasons, not reactive to a 10-game hot/cold streak.
    """
    # _TEAM_BIAS only exists in mlb_model.py today — no other sport's
    # model.py reads a team-bias correction at all, so computing this for
    # any other sport was pure waste, AND (until this guard) actively
    # harmful: the write below was unconditional, so every sport's turn in
    # the _recompute_all_calibration('MLB'), ('NFL'), ('CFB'), ... loop
    # overwrote mlb_model._TEAM_BIAS with that OTHER sport's bias dict —
    # keyed by that sport's own team names, which never match MLB team
    # names, so MLB's team-bias correction was silently going to ~0 after
    # every single recalibration cycle (every 20 min) once a later sport
    # in the loop order ran. Revisit this guard if team-bias support is
    # ever added to another sport's model.py.
    if sport != 'MLB':
        return

    import mlb_model as _mlb_m

    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_prob.isnot(None),
        ).all()

    team_records = defaultdict(list)
    for p in resolved:
        pred_home = p.home_prob or 0.5
        won_home  = bool(p.home_won)
        team_records[p.home_team].append((pred_home,      won_home))
        team_records[p.away_team].append((1.0 - pred_home, not won_home))

    MIN_N    = 30
    SHRINK   = 0.30
    new_bias = {}
    for team, recs in team_records.items():
        n = len(recs)
        if n < MIN_N:
            continue
        avg_pred  = sum(p for p, _ in recs) / n
        actual_wr = sum(1 for _, w in recs if w) / n
        raw_bias  = actual_wr - avg_pred
        alpha     = min(n / 150.0, 1.0)
        shrunk    = round(raw_bias * SHRINK * alpha, 4)
        if abs(shrunk) >= 0.005:
            new_bias[team] = shrunk

    _mlb_m._TEAM_BIAS = new_bias
    _save_team_bias_snapshot(sport, new_bias)

    n_teams = len(new_bias)
    total   = len(resolved)
    print(f'[team-bias] recomputed from {total} {sport} games: '
          f'{n_teams} teams with |bias|≥0.005 (n≥{MIN_N} per team)', flush=True)


_MARKET_EDGE_MODEL_MODULE = {
    'MLB': mlb_model, 'NFL': nfl_model, 'NBA': nba_model, 'WNBA': wnba_model,
    'NHL': nhl_model, 'CFB': cfb_model, 'CBB': cbb_model,
}


def _recompute_market_edge_shrink(sport='MLB'):
    """Auto-recalibrate the model-vs-market disagreement shrink rate from
    resolved games for `sport`.

    Each *_model.py pulls a model's probability back toward the market once
    they disagree by more than a fixed 10pp threshold (see the "Shrink large
    model-vs-market disagreements" block in predict()). The 10pp threshold
    itself stays fixed and hand-chosen; only the *rate* — how much of the
    excess beyond 10pp to pull back — is refit here from data, replacing the
    25% prior that MLB's initial one-off 50-game study produced.

    For each resolved game with odds, compute the model's edge over the
    vig-free market on its own pick side, keep only games where |edge| > 10pp,
    then solve for the rate that would have made the bucket's average
    predicted probability match its actual win rate. That raw rate is blended
    with the 25% prior via a credibility weight (alpha = min(n/80, 1.0)) so a
    handful of games can't swing the correction — same style as
    _recompute_team_bias's alpha = min(n/150, 1.0) above. Sports with fewer
    than MIN_N large-edge games keep whatever they had (prior on first run,
    else their last recomputed snapshot) rather than overfitting to noise.
    """
    mod = _MARKET_EDGE_MODEL_MODULE.get(sport)
    if mod is None:
        return

    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_prob.isnot(None),
            GamePrediction.home_odds.isnot(None),
            GamePrediction.away_odds.isnot(None),
        ).all()

    _CAP = 0.10  # matches the fixed threshold hardcoded in each *_model.py
    records = []  # (pick_prob, market_pick_prob, model_won)
    for p in resolved:
        vf_h, vf_a = _vig_free_implied(p.home_odds, p.away_odds)
        if vf_h is None:
            continue
        fav_home    = (p.home_prob or 0.5) >= 0.5
        pick_prob   = p.home_prob if fav_home else 1.0 - p.home_prob
        market_prob = vf_h if fav_home else vf_a
        model_won   = fav_home == bool(p.home_won)
        records.append((pick_prob, market_prob, model_won))

    bucket = [(pp, mp, w) for pp, mp, w in records if abs(pp - mp) > _CAP]
    n = len(bucket)

    MIN_N = 20
    if n < MIN_N:
        print(f'[market-edge] {sport}: only {n} large-edge games (<{MIN_N}), '
              f'keeping rate={mod._MKT_EDGE_RATE:.2f}', flush=True)
        return

    avg_model  = sum(pp for pp, _, _ in bucket) / n
    actual_wr  = sum(1 for _, _, w in bucket if w) / n
    avg_excess = sum(abs(pp - mp) - _CAP for pp, mp, _ in bucket) / n
    if avg_excess <= 0:
        return

    raw_rate = max(0.0, min(1.0, (avg_model - actual_wr) / avg_excess))
    alpha    = min(n / 80.0, 1.0)
    new_rate = round(market_edge_calibration.PRIOR_RATE * (1 - alpha) + raw_rate * alpha, 4)

    mod._MKT_EDGE_RATE = new_rate
    market_edge_calibration.save_snapshot(sport, new_rate, n)

    print(f'[market-edge] {sport} recomputed from {n} large-edge games: '
          f'model_avg={avg_model:.1%} actual_wr={actual_wr:.1%} '
          f'raw_rate={raw_rate:.2f} -> applied_rate={new_rate:.2f} (alpha={alpha:.2f})',
          flush=True)


def _omen_blend(vals, prior, baseline_roi, min_n=5, norm=60.0):
    """Credibility-weighted blend of a bucket's empirical ROI (relative to
    baseline_roi) toward its hand-tuned prior — shared by every trust-weight
    recompute pass (moneyline, spread, ...) so the blend math lives in one
    place. alpha = min(n/50, 1.0): 100% prior below `min_n` samples, 100%
    empirical at n>=50. `norm` controls how many ROI points of relative lift
    map to the full 0-1 range (default ±30% -> norm=60)."""
    n = len(vals)
    if n < min_n:
        return prior
    avg = sum(vals) / n
    empirical = max(0.05, min(1.0, 0.5 + (avg - baseline_roi) / norm))
    alpha = min(n / 50.0, 1.0)
    return round(alpha * empirical + (1 - alpha) * prior, 4)


def _recompute_omen_weights(sport='MLB'):
    """
    Derive per-bucket ROI weights from resolved game_predictions and update
    _OMEN_WEIGHTS in place. Called at startup and after each nightly resolve.

    Credibility blend: alpha = min(n_bucket / 50, 1.0).
      - n < 5  → 100% prior
      - n = 25 → 50% empirical
      - n >= 50 → 100% empirical
    Normalization: ±30% ROI above/below baseline maps to the full 0–1 scale.
    """
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_odds.isnot(None),
            GamePrediction.away_odds.isnot(None),
        ).all()

    n_total = len(resolved)
    if n_total < 10:
        return  # too few games for any empirical signal

    # Baseline ROI across all picks (denominator for lift)
    base_vals = []
    for p in resolved:
        fav_home  = (p.home_prob or 0.5) >= 0.5
        model_won = fav_home == bool(p.home_won)
        pick_odds = p.home_odds if fav_home else p.away_odds
        if not pick_odds:
            continue
        try:
            o = int(pick_odds)
            profit = o / 100.0 if o > 0 else 100.0 / (-o)
            base_vals.append(profit if model_won else -1.0)
        except (TypeError, ValueError):
            pass
    if not base_vals:
        return
    baseline_roi = sum(base_vals) / len(base_vals) * 100  # %

    cons_bkts   = {k: [] for k in _PRIOR_CONS}
    edge_bkts   = {k: [] for k in _PRIOR_EDGE}
    favdog_bkts = {k: [] for k in _PRIOR_FAVDOG}
    calib_bkts  = {k: [] for k in _PRIOR_CALIB}

    for p in resolved:
        fav_home  = (p.home_prob or 0.5) >= 0.5
        model_won = fav_home == bool(p.home_won)
        pick_odds = p.home_odds if fav_home else p.away_odds
        if not pick_odds:
            continue
        try:
            o = int(pick_odds)
            profit = o / 100.0 if o > 0 else 100.0 / (-o)
            roi_pct = (profit if model_won else -1.0) * 100
        except (TypeError, ValueError):
            continue

        # Consensus bucket
        ck = _consensus_bucket(p.factors_json, fav_home)
        cons_bkts[ck].append(roi_pct)

        # Edge zone bucket
        edge = _pick_edge_pct(p.home_prob, p.home_odds, p.away_odds)
        if edge is not None:
            e = edge
            if e < -6:    ek = '< -6%'
            elif e < -2:  ek = '-6 to -2%'
            elif e <= 5:  ek = '-2 to +5%'
            elif e <= 10: ek = '+5 to +10%'
            else:         ek = '> +10%'
            edge_bkts[ek].append(roi_pct)

        # Fav/Dog bucket (is our pick the market favorite or underdog?)
        vf_h, vf_a = _vig_free_implied(p.home_odds, p.away_odds)
        if vf_h is not None:
            mkt_prob = vf_h if fav_home else vf_a
            favdog_bkts['Fav' if mkt_prob >= 0.5 else 'Dog'].append(roi_pct)

        # Calibration bucket (pick_prob range → historical ROI)
        pick_prob_pct = (p.home_prob if fav_home else 1.0 - p.home_prob) * 100
        if pick_prob_pct is not None:
            if pick_prob_pct < 52:   cbk = '50–52%'
            elif pick_prob_pct < 54: cbk = '52–54%'
            elif pick_prob_pct < 56: cbk = '54–56%'
            elif pick_prob_pct < 58: cbk = '56–58%'
            elif pick_prob_pct < 60: cbk = '58–60%'
            elif pick_prob_pct < 65: cbk = '60–65%'
            elif pick_prob_pct < 70: cbk = '65–70%'
            else:                    cbk = '70–75%'
            calib_bkts[cbk].append(roi_pct)

    new_weights = {
        'cons':   {k: _omen_blend(cons_bkts[k],   _PRIOR_CONS[k],   baseline_roi) for k in cons_bkts},
        'edge':   {k: _omen_blend(edge_bkts[k],   _PRIOR_EDGE[k],   baseline_roi) for k in edge_bkts},
        'favdog': {k: _omen_blend(favdog_bkts[k], _PRIOR_FAVDOG[k], baseline_roi) for k in favdog_bkts},
        'calib':  {k: _omen_blend(calib_bkts[k],  _PRIOR_CALIB[k],  baseline_roi) for k in calib_bkts},
        'n': n_total,
        'baseline_roi': round(baseline_roi, 2),
        'computed_at': datetime.now(timezone.utc).isoformat(),
    }

    with _OMEN_LOCK:
        _OMEN_WEIGHTS[sport] = new_weights
    _save_calib_snapshot('omen_weights', sport, new_weights)

    print(f'[omen-weights] recomputed from {n_total} {sport} games '
          f'(baseline ROI {baseline_roi:+.1f}%). '
          f'Cons: {new_weights["cons"]}', flush=True)


def _omen_score(home_prob, home_odds, away_odds, factors_json, sport='MLB', detail=False):
    """
    0-100 composite omen score for ranking recommendations.

    Components (50/40/0/10 split; per-bucket weights adapt from history):
      50% factor consensus   — % of significant factors aligned with pick
      40% edge zone          — market agreement bucket, calibrated from outcomes
       0% fav/dog            — computed (and returned in `detail`) but currently
                                unweighted; dog picks have run −9% ROI historically,
                                reweight here if that keeps holding up
      10% calibration bucket — pick_prob range → historical ROI (56-58% danger zone)

    Weights start as hand-tuned priors and blend toward empirical ROI-derived
    values as resolved game count grows (credibility: full empirical at n ≥ 50).
    _OMEN_WEIGHTS is namespaced per sport — pass the right `sport` or this
    silently falls back to fresh priors instead of that sport's own
    calibrated weights (see _recompute_omen_weights's docstring for why
    this used to be a single dict shared across every sport).

    When detail=True, returns a dict with per-component values for radar chart display.
    Always pass home_prob (not pick_prob) — fav_home is derived internally.
    """
    edge = _pick_edge_pct(home_prob, home_odds, away_odds)
    if edge is None:
        return ({} if detail else 0)

    with _OMEN_LOCK:
        w = dict(_OMEN_WEIGHTS.get(sport) or _default_omen_weights())

    fav_home  = (home_prob or 0.5) >= 0.5
    pick_prob = (home_prob or 0.5) if fav_home else 1.0 - (home_prob or 0.5)

    # Factor consensus
    cons_val = 0.5
    ck = '40–60%'
    try:
        factors = json.loads(factors_json or '[]')
        sig = [(l, c) for l, c in (factors or []) if abs(c) > 0.03]
        if sig:
            total_w  = sum(abs(c) for _, c in sig)
            align_w  = sum(abs(c) for _, c in sig if (c > 0) == fav_home)
            ratio    = align_w / total_w if total_w > 0 else 0.5
            if ratio < 0.20:   ck = '0–20%'
            elif ratio < 0.40: ck = '20–40%'
            elif ratio < 0.60: ck = '40–60%'
            elif ratio < 0.80: ck = '60–80%'
            else:              ck = '80–100%'
            # Blend calibrated bucket weight (70%) with raw ratio (30%)
            cons_val = 0.70 * w['cons'].get(ck, 0.5) + 0.30 * ratio
    except Exception:
        pass

    # Edge zone
    e = edge or 0
    if e < -6:    ek = '< -6%'
    elif e < -2:  ek = '-6 to -2%'
    elif e <= 5:  ek = '-2 to +5%'
    elif e <= 10: ek = '+5 to +10%'
    else:         ek = '> +10%'
    edge_val = w['edge'].get(ek, 0.5)

    # Fav/Dog: is our pick the market favorite or underdog?
    favdog_val = 0.5
    fl = '—'
    vf_h, vf_a = _vig_free_implied(home_odds, away_odds)
    if vf_h is not None:
        mkt_prob = vf_h if fav_home else vf_a
        fl = 'Fav' if mkt_prob >= 0.5 else 'Dog'
        favdog_val = w['favdog'].get(fl, 0.5)

    # Calibration bucket: pick_prob range → historical ROI signal
    pp = pick_prob * 100
    if pp < 52:   cbk = '50–52%'
    elif pp < 54: cbk = '52–54%'
    elif pp < 56: cbk = '54–56%'
    elif pp < 58: cbk = '56–58%'
    elif pp < 60: cbk = '58–60%'
    elif pp < 65: cbk = '60–65%'
    elif pp < 70: cbk = '65–70%'
    else:         cbk = '70–75%'
    calib_val = w['calib'].get(cbk, 0.5)

    raw = (0.50 * cons_val + 0.40 * edge_val + 0.00 * favdog_val + 0.10 * calib_val)
    score = round(raw * 100)

    if detail:
        return {
            'score': score,
            'c':  round(cons_val,   3), 'cl': ck,
            'e':  round(edge_val,   3), 'el': ek,
            'f':  round(favdog_val, 3), 'fl': fl,
            'k':  round(calib_val,  3), 'kl': cbk,
        }
    return score


# ── Spread Omen Score (spread_model.VALIDATED_SPORTS — none today) ────
# Same composite-scoring idea as _omen_score above, applied to the spread
# market instead of moneyline. No new DB column: everything is replayed from
# the already-persisted factors_json via spread_model.weighted_factors/
# cover_prob, the same way _recompute_spread_confidence_tiers already proves
# out for margin alone. Deliberately recomputes cover_prob fresh here rather
# than trusting the stored spread_cover_prob column, which is populated via
# spread_proxy (not spread_model) at write time — see spread_model.py's
# VALIDATED_SPORTS docstring: same pick side, different probability
# magnitude, which matters for edge/calibration bucketing.
_SPREAD_OMEN_WEIGHTS = {}

# Minimum _spread_omen_score to earn a spread ★ (_best_market_pick) or count
# as a recommended pick in the historical replay (_recommended_bets_history).
# Set from the first live backtest on real NHL data (982 resolved picks):
# score < 28 ran 35.2% WR / -39.7% ROI (n=54) while every bucket >= 28 cleared
# +8% to +24% ROI. Revisit this cutoff once more sports/seasons accumulate —
# it's fit from NHL's bucket boundaries, not re-derived per sport.
# Caveat (2026-11-10): those 982 picks were graded at -110 placeholder
# prices (real NHL puck-line prices only exist from ~Oct 2026), so the ROI
# buckets behind this cutoff aren't real. Re-derive it on real prices before
# any sport rejoins spread_model.VALIDATED_SPORTS.
_SPREAD_OMEN_FLOOR = 28

# NHL moneyline-specific gate, on top of _market_qualifies' sport-agnostic
# edge>=4/Kelly>0/b>=0.25 bar. Backtest on 789 resolved NHL games with real
# market odds (2026-01-07 through 2026-10-23, via espn_odds_backfill.py)
# found the generic 4pt floor was anti-selective for NHL specifically: the
# qualifying subset ran -21.2% ROI (n=46) while just flat-betting every
# model-favored game ran -3.0% (n=789) — vig-free MARKET implied probability
# tracked actual outcomes almost exactly, so a model/market disagreement is
# usually the model being wrong, not a real edge. Two things held up across
# cuts: (1) edge>=8 alone moved the subset to -0.9% ROI (n=14) with a clean
# monotonic trend as the floor rises further; (2) near-coin-flip pricing
# (-110 to +110) was the single worst bucket even unfiltered (34.8% WR,
# n=23) and every edge>=4 qualifier priced in that band lost (4-for-4).
# Combined: n=12, 66.7% WR, +15.6% ROI. NOT cross-validated — a chronological
# split has ~0 games at edge>=8 in the first half of the sample, so this is
# fit and checked on the same ~12-20 games, not confirmed on a held-out
# period. Revisit (and ideally loosen) once a full season accumulates.
_NHL_ML_EDGE_FLOOR = 8
_NHL_ML_COINFLIP_BAND = (-110, 110)  # [lo, hi) American odds to exclude


def _nhl_ml_gate_passes(edge, amer_odds):
    """True unless this NHL moneyline pick fails the extra edge-floor/
    coin-flip-pricing checks above. No-op for every other sport/market."""
    try:
        amer_odds = float(amer_odds)
    except (TypeError, ValueError):
        return True
    if edge < _NHL_ML_EDGE_FLOOR:
        return False
    lo, hi = _NHL_ML_COINFLIP_BAND
    if lo <= amer_odds < hi:
        return False
    return True


# NBA moneyline-specific gate — same spirit as the NHL one above, different
# mechanism. Backtest on 726 resolved NBA games with real market odds found
# edge size wasn't the problem (raising the floor made ROI monotonically
# WORSE: edge>=4 ran -4.6% ROI n=146, edge>=10 ran -19.1% n=72 — the opposite
# direction from NHL). The actual culprit is price range: picks priced -180
# to -110 (short/moderate favorites) ran 45-51% WR / -16% to -20% ROI among
# edge>=4 qualifiers, while heavier favorites (-250 or shorter) were solidly
# profitable (70-88% WR, +1.6% to +15.1% ROI). Excluding that band: n=71,
# 80.3% WR, +12.3% ROI — and unlike the NHL gate, this DOES hold up on a
# chronological train/test split: first half n=40 +4.9% ROI, second half
# n=31 +21.9% ROI, both positive independently. Edge floor stays at the
# generic 4pt bar; only the price band is excluded.
_NBA_ML_WEAK_PRICE_BAND = (-180, -110)  # [lo, hi) American odds to exclude


def _nba_ml_gate_passes(amer_odds):
    """True unless this NBA moneyline pick falls in the weak price band
    above. No-op for every other sport/market."""
    try:
        amer_odds = float(amer_odds)
    except (TypeError, ValueError):
        return True
    lo, hi = _NBA_ML_WEAK_PRICE_BAND
    return not (lo <= amer_odds < hi)


# NHL spread-specific gate, on top of the generic _market_qualifies bar and
# the _SPREAD_OMEN_FLOOR check above. Backtest on 1,020 resolved NHL spread
# picks (game_predictions.spread_pick_roi, through 2026-10-25) found picks
# priced -180 to -110 on the picked side ran 50.0% win rate / -17.0% ROI
# (n=46), while every other NHL spread pick combined ran 61.6% WR / +14.3%
# ROI (n=974) — the same price-band shape as the NBA ML gate above, just a
# different sport/market. NOT cross-validated on a chronological split: all
# 46 qualifying picks fall in the most recent ~3.5 weeks of a sample that
# otherwise goes back to 2025-12-07, so there's no earlier stretch to check
# this against yet — revisit once more of the season accumulates. Sport-
# specific and NOT applied anywhere else: the same band tested as this
# sport's STRONGEST bucket for CFB/NFL spread (+14.9%/+22.2% ROI) and
# NBA's spread model is weak in every band, not just this one (already
# excluded entirely — see spread_model.VALIDATED_SPORTS) — so this is
# deliberately NHL-only, not a generic rule.
_NHL_SPREAD_WEAK_PRICE_BAND = (-180, -110)  # [lo, hi) American odds to exclude


def _nhl_spread_gate_passes(amer_odds):
    """True unless this NHL spread pick falls in the weak price band
    above. No-op for every other sport/market."""
    try:
        amer_odds = float(amer_odds)
    except (TypeError, ValueError):
        return True
    lo, hi = _NHL_SPREAD_WEAK_PRICE_BAND
    return not (lo <= amer_odds < hi)


def _default_spread_omen_weights():
    return _default_omen_weights()


def _spread_pick_vars(sport, factors_json, spread_pick_line, spread_home_price, spread_away_price):
    """Shared per-row extraction for _recompute_spread_omen_weights and
    _spread_omen_score. Returns (favors_home, pick_prob, mkt_implied,
    amer_odds, wf_rows) or None if this row can't be evaluated — either
    missing fields, or spread_model has no fitted coefficients for `sport`.
    `factors_json` accepts either a stored JSON string (resolved GamePrediction
    rows) or an already-parsed [(label, contrib), ...] list (the live
    model.get('factors') _best_market_pick works with) — same shape either way."""
    if not factors_json or spread_pick_line is None or not spread_home_price or not spread_away_price:
        return None
    if isinstance(factors_json, str):
        try:
            factors = json.loads(factors_json)
        except Exception:
            return None
    else:
        factors = factors_json
    if not factors:
        return None
    cover_prob = spread_model.cover_prob(sport, factors, spread_pick_line)
    if cover_prob is None:
        return None
    vf_h, vf_a = _vig_free_implied(spread_home_price, spread_away_price)
    if vf_h is None:
        return None
    favors_home = cover_prob >= vf_h   # edge side, as _best_market_pick picks it
    pick_prob   = cover_prob if favors_home else 1.0 - cover_prob
    mkt_implied = vf_h if favors_home else vf_a
    amer_odds   = spread_home_price if favors_home else spread_away_price
    wf          = spread_model.weighted_factors(sport, factors)
    wf_rows     = wf['rows'] if wf else []
    return favors_home, pick_prob, mkt_implied, amer_odds, wf_rows


def _recompute_spread_omen_weights(sport):
    """Spread-market sibling of _recompute_omen_weights — same bucket/blend
    machinery (_omen_blend, _PRIOR_*), applied to resolved spread picks
    instead of moneyline. No-ops for sports outside spread_model.VALIDATED_SPORTS
    (today: MLB) since there's no fitted factor model to replay otherwise.
    Called from _recompute_all_calibration alongside the moneyline pass."""
    if sport not in spread_model.VALIDATED_SPORTS:
        return

    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.spread_covered.isnot(None),
            GamePrediction.factors_json.isnot(None),
            GamePrediction.spread_pick_line.isnot(None),
            GamePrediction.spread_home_price.isnot(None),
            GamePrediction.spread_away_price.isnot(None),
        ).all()

    base_vals = []
    rows = []
    for p in resolved:
        ext = _spread_pick_vars(sport, p.factors_json, p.spread_pick_line,
                                 p.spread_home_price, p.spread_away_price)
        if ext is None:
            continue
        favors_home, pick_prob, mkt_implied, amer_odds, wf_rows = ext
        won = bool(p.spread_covered) == favors_home
        try:
            o = int(amer_odds)
            profit = o / 100.0 if o > 0 else 100.0 / (-o)
        except (TypeError, ValueError):
            continue
        base_vals.append(profit if won else -1.0)
        edge = round((pick_prob - mkt_implied) * 100, 1)
        roi_pct = (profit if won else -1.0) * 100
        rows.append((favors_home, pick_prob, edge, mkt_implied, wf_rows, roi_pct))

    n_total = len(rows)
    if n_total < 10 or not base_vals:
        return  # too few replayable games for any empirical signal
    baseline_roi = sum(base_vals) / len(base_vals) * 100

    cons_bkts   = {k: [] for k in _PRIOR_CONS}
    edge_bkts   = {k: [] for k in _PRIOR_EDGE}
    favdog_bkts = {k: [] for k in _PRIOR_FAVDOG}
    calib_bkts  = {k: [] for k in _PRIOR_CALIB}

    for favors_home, pick_prob, edge, mkt_implied, wf_rows, roi_pct in rows:
        ck = _consensus_bucket_from_pairs(wf_rows, favors_home)
        cons_bkts[ck].append(roi_pct)

        if edge < -6:    ek = '< -6%'
        elif edge < -2:  ek = '-6 to -2%'
        elif edge <= 5:  ek = '-2 to +5%'
        elif edge <= 10: ek = '+5 to +10%'
        else:            ek = '> +10%'
        edge_bkts[ek].append(roi_pct)

        favdog_bkts['Fav' if mkt_implied >= 0.5 else 'Dog'].append(roi_pct)

        pp = pick_prob * 100
        if pp < 52:   cbk = '50–52%'
        elif pp < 54: cbk = '52–54%'
        elif pp < 56: cbk = '54–56%'
        elif pp < 58: cbk = '56–58%'
        elif pp < 60: cbk = '58–60%'
        elif pp < 65: cbk = '60–65%'
        elif pp < 70: cbk = '65–70%'
        else:         cbk = '70–75%'
        calib_bkts[cbk].append(roi_pct)

    new_weights = {
        'cons':   {k: _omen_blend(cons_bkts[k],   _PRIOR_CONS[k],   baseline_roi) for k in cons_bkts},
        'edge':   {k: _omen_blend(edge_bkts[k],   _PRIOR_EDGE[k],   baseline_roi) for k in edge_bkts},
        'favdog': {k: _omen_blend(favdog_bkts[k], _PRIOR_FAVDOG[k], baseline_roi) for k in favdog_bkts},
        'calib':  {k: _omen_blend(calib_bkts[k],  _PRIOR_CALIB[k],  baseline_roi) for k in calib_bkts},
        'n': n_total,
        'baseline_roi': round(baseline_roi, 2),
        'computed_at': datetime.now(timezone.utc).isoformat(),
    }

    with _OMEN_LOCK:
        _SPREAD_OMEN_WEIGHTS[sport] = new_weights
    _save_calib_snapshot('spread_omen_weights', sport, new_weights)

    print(f'[spread-omen-weights] recomputed from {n_total} {sport} spread picks '
          f'(baseline ROI {baseline_roi:+.1f}%).', flush=True)


def _spread_omen_score(sport, factors_json, spread_pick_line, spread_home_price,
                         spread_away_price, detail=False):
    """Spread-market sibling of _omen_score — same 50/40/0/10 component
    blend and _PRIOR_*/credibility machinery, but scored against a fresh
    spread_model.cover_prob/weighted_factors replay (_spread_pick_vars)
    instead of moneyline's home_prob/factors_json. 0-100, or a detail dict
    when detail=True. Returns 0 (or {}) if this sport has no fitted
    spread_model or the row is missing required fields."""
    if sport not in spread_model.VALIDATED_SPORTS:
        return ({} if detail else 0)
    ext = _spread_pick_vars(sport, factors_json, spread_pick_line, spread_home_price, spread_away_price)
    if ext is None:
        return ({} if detail else 0)
    favors_home, pick_prob, mkt_implied, amer_odds, wf_rows = ext
    edge = round((pick_prob - mkt_implied) * 100, 1)

    with _OMEN_LOCK:
        w = dict(_SPREAD_OMEN_WEIGHTS.get(sport) or _default_spread_omen_weights())

    sig = [(l, c) for l, c in (wf_rows or []) if abs(c) > 0.03]
    if sig:
        total_w  = sum(abs(c) for _, c in sig)
        align_w  = sum(abs(c) for _, c in sig if (c > 0) == favors_home)
        ratio    = align_w / total_w if total_w > 0 else 0.5
        ck       = _consensus_bucket_from_pairs(wf_rows, favors_home)
        cons_val = 0.70 * w['cons'].get(ck, 0.5) + 0.30 * ratio
    else:
        cons_val, ck = 0.5, '40–60%'

    e = edge or 0
    if e < -6:    ek = '< -6%'
    elif e < -2:  ek = '-6 to -2%'
    elif e <= 5:  ek = '-2 to +5%'
    elif e <= 10: ek = '+5 to +10%'
    else:         ek = '> +10%'
    edge_val = w['edge'].get(ek, 0.5)

    fl = 'Fav' if mkt_implied >= 0.5 else 'Dog'
    favdog_val = w['favdog'].get(fl, 0.5)

    pp = pick_prob * 100
    if pp < 52:   cbk = '50–52%'
    elif pp < 54: cbk = '52–54%'
    elif pp < 56: cbk = '54–56%'
    elif pp < 58: cbk = '56–58%'
    elif pp < 60: cbk = '58–60%'
    elif pp < 65: cbk = '60–65%'
    elif pp < 70: cbk = '65–70%'
    else:         cbk = '70–75%'
    calib_val = w['calib'].get(cbk, 0.5)

    raw = (0.50 * cons_val + 0.40 * edge_val + 0.00 * favdog_val + 0.10 * calib_val)
    score = round(raw * 100)

    if detail:
        return {
            'score': score,
            'c':  round(cons_val,   3), 'cl': ck,
            'e':  round(edge_val,   3), 'el': ek,
            'f':  round(favdog_val, 3), 'fl': fl,
            'k':  round(calib_val,  3), 'kl': cbk,
        }
    return score


def _phantom_score(td, clv_pct=None, line_move_pct=None):
    """Phantom Score — line-movement-aware ranking formula (formerly
    'Experimental'): 0.4*edge + 0.3*market_signal + 0.2*consensus + 0.1*calib.
    Named for what it's actually reading: sharp money moving unseen through
    the line before most books (or bettors) notice.

    market_signal uses the best available market movement source:
      - line_move_pct: opening → current/close (preferred; works pre-game and post-game)
      - clv_pct: entry → close fallback for resolved games without opening odds stored
      Both normalised to 0-1: 0.5 + pct/10, capped at [0, 1]. Returns 0 if neither available.

    Returns a 0-1 raw value (×100 to match Omen Score's 0-100 scale) — see
    _primary_score, which does that scaling for the sports that use this as
    their live ranking score.
    """
    if not td:
        return 0.0
    signal_pct = line_move_pct if line_move_pct is not None else clv_pct
    if signal_pct is None:
        return 0.0
    signal_val = max(0.0, min(1.0, 0.5 + signal_pct / 10.0))
    return (0.40 * (td.get('e') or 0) +
            0.30 * signal_val +
            0.20 * (td.get('c') or 0) +
            0.10 * (td.get('k') or 0))


# ── Recommendation ranking ─────────────────────────────────────────────────────
# Default is the Omen Score (_omen_score). MLB and CFB rank by the Phantom
# Score instead — a 2026-10-20 backtest replaying both formulas over every
# resolved game with odds (re-ranking each day's slate and checking the #1
# pick only, since that's the one that actually gets bet) showed Phantom
# beating Omen on MLB (n=120, +1.2% vs -3.1% ROI) and CFB (n=20, +8.1% vs
# +5.1% ROI) — sports where pre-game line movement carries real signal.
# Omen stayed ahead in NHL/WNBA, so it remains the default. The old Sharp
# Score (_sharp_score, 30% edge + 30% consensus + 20% calib + 20% line move)
# was retired the same day — it never beat either formula in any sport and
# dragged aggregate ROI negative everywhere.
_PHANTOM_SPORTS = {'MLB', 'CFB'}


def _primary_score(omen_detail, sport, line_move_pct=None, clv_pct=None):
    """The score that actually drives ranking/display for `sport` — Omen
    Score by default, Phantom Score for _PHANTOM_SPORTS. Falls back to Omen
    Score if Phantom has no market signal to work with (line_move_pct and
    clv_pct both None) rather than scoring the game a hard 0.
    Returns (score: int 0-100, kind: 'omen' | 'phantom')."""
    if not omen_detail:
        return 0, 'omen'
    if sport in _PHANTOM_SPORTS:
        signal = line_move_pct if line_move_pct is not None else clv_pct
        if signal is not None:
            return round(_phantom_score(omen_detail, clv_pct=clv_pct, line_move_pct=line_move_pct) * 100), 'phantom'
    return omen_detail.get('score', 0), 'omen'

def _odds_multiplier(pick_odds):
    """Post-score adjustment surfacing underdog value the weighted formula
    can't see on its own — none of the grid-searched components (edge,
    calibration/fav-dog, line-move, movement) distinguish a +120 dog from
    a -130 favorite at equivalent edge. Historically (n=463 resolved MLB
    games, 2026-06-29 analysis) dogs at +110-or-worse returned +54.3% ROI vs
    -13.7% for heavy favorites at -150-or-better, with the bulk of volume
    (favorites + pick'em, ~92% of games) flat-to-negative. Validated via
    train/test split before adopting: held up with consistent improvement
    across Top1-5 on 2 of 3 splits; mixed on the third (the same chronological
    split that's been a noisy outlier for every other change validated this
    session — not a multiplier-specific weakness).

    Deliberately applied AFTER the weighted sum, not folded into it — these
    values are hand-set from the bucket breakdown, not grid-searched, so they
    shouldn't be treated as equally validated as e/k/m. Revisit if the
    underdog sample (currently n=37) starts moving these numbers meaningfully.
    """
    if pick_odds is None:
        return 1.0
    try:
        odds = int(pick_odds)
    except (TypeError, ValueError):
        return 1.0
    if odds <= -150:
        return 0.70
    if odds <= -110:
        return 0.85
    if odds < 110:
        return 1.0
    return 1.2


def _unified_score(td, market_val=0.5, movement_val=0.5, pick_odds=None):
    """The score every recommendation ranking sorts by. This is the Omen Score
    (td['score']) — the old separate 'Omen Score' composite was retired in
    favour of it. The extra args are ignored; kept so existing call sites
    (rank stats, alerts, daily picks) needn't change."""
    if not td:
        return 0
    return td.get('score', 0) or 0


_UNIFIED_RANK_BUCKETS = [('#1', 1, 1), ('#2-3', 2, 3), ('#4-6', 4, 6), ('#7+', 7, 999)]
_UNIFIED_RANK_STATS = {}   # {sport: {bucket_label: {'n': int, 'wr': float}}}
_UNIFIED_RANK_LOCK = threading.Lock()


def _unified_rank_bucket(rank):
    for label, lo, hi in _UNIFIED_RANK_BUCKETS:
        if lo <= rank <= hi:
            return label
    return None


def _recompute_unified_rank_stats(sport='MLB'):
    """Retroactive win-rate per Omen-Score daily-rank bucket (#1, #2-3, #4-6, #7+),
    from resolved games with odds. Same ranking logic as the Rank Comparison table
    in model_performance(), cached here so /api/empirical_info can look it up cheaply.
    """
    from itertools import groupby as _igroupby

    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_odds.isnot(None),
            GamePrediction.away_odds.isnot(None),
        ).all()

    games = [p for p in resolved if p.pick_roi is not None and p.home_odds and p.away_odds]
    bucket_games = {label: [] for label, _, _ in _UNIFIED_RANK_BUCKETS}

    for _dt, _grp in _igroupby(sorted(games, key=lambda x: x.game_date), key=lambda x: x.game_date):
        day = list(_grp)
        scored = []
        for g in day:
            td = _omen_score(g.home_prob, g.home_odds, g.away_odds, g.factors_json, sport=sport, detail=True)
            lm = _line_move_pct(g.home_prob, g.closing_home_odds or g.home_odds,
                                 g.closing_away_odds or g.away_odds,
                                 g.opening_home_odds, g.opening_away_odds)
            signal_pct = lm if lm is not None else g.pick_clv
            m_val = max(0.0, min(1.0, 0.5 + signal_pct / 10.0)) if signal_pct is not None else 0.5
            mv_val = _movement_value(g.movement_profile, sport=sport)
            fav_home = (g.home_prob or 0.5) >= 0.5
            pick_odds = g.home_odds if fav_home else g.away_odds
            scored.append((g, _unified_score(td, m_val, mv_val, pick_odds)))
        scored.sort(key=lambda x: -x[1])
        for rank, (g, _) in enumerate(scored, 1):
            label = _unified_rank_bucket(rank)
            if label:
                bucket_games[label].append(g)

    stats = {}
    for label, _, _ in _UNIFIED_RANK_BUCKETS:
        bkt = bucket_games[label]
        if not bkt:
            continue
        fav_home = {g.id: (g.home_prob or 0.5) >= 0.5 for g in bkt}
        wins = sum(1 for g in bkt if fav_home[g.id] == bool(g.home_won))
        stats[label] = {'n': len(bkt), 'wr': round(100 * wins / len(bkt), 1)}

    with _UNIFIED_RANK_LOCK:
        _UNIFIED_RANK_STATS[sport] = stats
    _save_calib_snapshot('unified_rank_stats', sport, stats)

    print(f'[unified-rank-stats] recomputed from {len(games)} {sport} games: {stats}', flush=True)


# Direction-split: 'for' = line moved toward our pick, 'against' = toward the
# opponent. 'flat'/'static'/'no_data' aren't split — their whole definition is
# "no meaningful net move," so a direction would just be noise. Splitting the
# other 5 shapes roughly halves an already-thin sample per bucket, but lumping
# "Late Sharp toward us" with "Late Sharp against us" was hiding the one
# distinction that actually matters for whether a sharp move is good or bad news.
_MOVEMENT_SHAPES_DIRECTIONAL = ['early_sharp', 'late_sharp', 'sustained', 'reversal', 'minimal']
_MOVEMENT_PROFILES = (
    [f'{s}_for' for s in _MOVEMENT_SHAPES_DIRECTIONAL] +
    [f'{s}_against' for s in _MOVEMENT_SHAPES_DIRECTIONAL] +
    ['flat', 'static', 'no_data']
)
_PRIOR_MOVEMENT = {p: 0.5 for p in _MOVEMENT_PROFILES}


def _default_movement_weights():
    return dict(_PRIOR_MOVEMENT, n=0, computed_at=None)


# {sport: {...}} — used to be one flat dict shared across every sport's
# calibration pass (same bug class as _CONS_CALIB/_OMEN_WEIGHTS elsewhere
# in this file), so whichever sport's _recompute_movement_weights ran last
# silently overwrote every other sport's movement-profile weights.
_MOVEMENT_WEIGHTS = {}
_MOVEMENT_LOCK = threading.Lock()

# Cross-sport pooled prior, used as the shrinkage target for a sport's own
# movement weights instead of the flat 0.5 neutral prior — see
# _global_movement_prior. Recomputed at most once per _GLOBAL_PRIOR_TTL
# seconds since _recompute_all_calibration loops over every sport and would
# otherwise re-scan the whole table once per sport in the same sweep.
_GLOBAL_MOVEMENT_PRIOR = {'weights': None, 'computed_at': 0.0}
_GLOBAL_PRIOR_TTL = 30.0


def _recompute_movement_profiles(sport='MLB'):
    """Classify and store the pre-game movement profile for any game missing
    one yet, using whatever odds_snapshot history is available. Most games
    will return None (no snapshots, or fewer than 3) until the snapshot table
    builds up real history — that's expected, not an error.

    Also reclassifies any game still on the old undirected scheme (e.g. plain
    'late_sharp' from before the for/against split) — self-healing so a
    one-time DB migration isn't needed when the label scheme changes."""
    import odds_history
    _old_scheme_labels = _MOVEMENT_SHAPES_DIRECTIONAL  # e.g. 'late_sharp' with no _for/_against suffix
    with app.app_context():
        preds = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            db.or_(
                GamePrediction.movement_profile.is_(None),
                GamePrediction.movement_profile.in_(_old_scheme_labels),
            ),
        ).all()
        import odds_api as _oa
        odds_sport_key = _oa.SPORT_KEYS.get(sport.lower(), sport.lower())
        n_classified = 0
        for p in preds:
            fav_home = (p.home_prob or 0.5) >= 0.5
            game_start = None
            if p.game_time_utc:
                try:
                    game_start = datetime.fromisoformat(p.game_time_utc.replace('Z', '+00:00'))
                except Exception:
                    game_start = None
            profile, move_pct = odds_history.classify_movement(
                odds_sport_key, p.home_team, p.away_team, fav_home, game_start)
            if profile:
                p.movement_profile = profile
                p.movement_pct = move_pct
                n_classified += 1
        if n_classified:
            db.session.commit()
    print(f'[movement-profiles] classified {n_classified} new {sport} games '
          f'(of {len(preds)} missing a profile)', flush=True)


def _global_movement_prior():
    """Pools resolved games across EVERY sport to estimate each movement
    profile's ROI effect, for use as the shrinkage target in a sport's own
    _recompute_movement_weights in place of the flat 0.5 neutral prior.

    The line-movement shape taxonomy (_classify_series) is pure time-series
    geometry with no sport-specific parameters, so "late_sharp_against" means
    the same thing mechanically in NFL as in MLB — but what it's WORTH (the
    ROI delta) can still differ by sport (liquidity, bettor mix). Pooling
    gives a thin-data sport (e.g. a newly-added one) a better-than-neutral
    fallback to lean on while it builds up its own sample, without ever
    overriding a sport's own evidence once that sample is large enough (see
    the alpha blend in _recompute_movement_weights, which already down-
    weights this prior as n grows).

    This prior itself shrinks toward flat 0.5 when the POOLED sample is
    still thin, and needs a bigger pooled sample than a single sport needs
    on its own (GLOBAL_MIN_N/ALPHA_NORM below are set higher than the
    per-sport MIN_N=5/50) — it's meant to be a more-informed fallback than
    flat neutral, not a shortcut around actually having data."""
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.home_won.isnot(None),
            GamePrediction.movement_profile.isnot(None),
            GamePrediction.pick_roi.isnot(None),
        ).all()

    base_vals = [p.pick_roi for p in resolved]
    baseline_roi = (sum(base_vals) / len(base_vals) * 100) if base_vals else 0.0

    bkts = {p: [] for p in _MOVEMENT_PROFILES}
    for p in resolved:
        if p.movement_profile in bkts:
            bkts[p.movement_profile].append(p.pick_roi * 100)

    NORM = 60.0
    GLOBAL_MIN_N = 20
    ALPHA_NORM = 150.0

    def _blend(vals):
        n = len(vals)
        if n < GLOBAL_MIN_N:
            return 0.5
        avg = sum(vals) / n
        empirical = max(0.05, min(1.0, 0.5 + (avg - baseline_roi) / NORM))
        alpha = min(n / ALPHA_NORM, 1.0)
        return round(alpha * empirical + (1 - alpha) * 0.5, 4)

    return {p: _blend(bkts[p]) for p in _MOVEMENT_PROFILES}


def _cached_global_movement_prior():
    now = time.time()
    with _MOVEMENT_LOCK:
        weights, computed_at = _GLOBAL_MOVEMENT_PRIOR['weights'], _GLOBAL_MOVEMENT_PRIOR['computed_at']
        if weights is not None and (now - computed_at) < _GLOBAL_PRIOR_TTL:
            return weights
    weights = _global_movement_prior()
    with _MOVEMENT_LOCK:
        _GLOBAL_MOVEMENT_PRIOR['weights'] = weights
        _GLOBAL_MOVEMENT_PRIOR['computed_at'] = now
    return weights


def _recompute_movement_weights(sport='MLB'):
    """ROI-derived weight per movement profile, same credibility-blend pattern
    as _recompute_omen_weights — blends toward a prior until a profile has
    enough resolved games in THIS sport to trust empirically. The prior is
    the cross-sport pooled estimate from _global_movement_prior (itself
    shrunk toward flat 0.5 when thin) rather than flat 0.5 directly, so a
    low-data sport borrows strength from every other sport's line-movement
    history instead of starting from "no opinion." Namespaced per sport in
    _MOVEMENT_WEIGHTS — see that dict's comment for why."""
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.movement_profile.isnot(None),
            GamePrediction.pick_roi.isnot(None),
        ).all()

    n_total = len(resolved)
    base_vals = [p.pick_roi for p in resolved]
    baseline_roi = (sum(base_vals) / len(base_vals) * 100) if base_vals else 0.0

    bkts = {p: [] for p in _MOVEMENT_PROFILES}
    for p in resolved:
        if p.movement_profile in bkts:
            bkts[p.movement_profile].append(p.pick_roi * 100)

    global_prior = _cached_global_movement_prior()

    NORM = 60.0
    MIN_N = 5

    def _blend(vals, prior):
        n = len(vals)
        if n < MIN_N:
            return prior
        avg = sum(vals) / n
        empirical = max(0.05, min(1.0, 0.5 + (avg - baseline_roi) / NORM))
        alpha = min(n / 50.0, 1.0)
        return round(alpha * empirical + (1 - alpha) * prior, 4)

    new_weights = {p: _blend(bkts[p], global_prior.get(p, _PRIOR_MOVEMENT[p])) for p in _MOVEMENT_PROFILES}
    new_weights['n'] = n_total
    new_weights['computed_at'] = datetime.now(timezone.utc).isoformat()

    with _MOVEMENT_LOCK:
        _MOVEMENT_WEIGHTS[sport] = new_weights
    _save_calib_snapshot('movement_weights', sport, new_weights)

    print(f'[movement-weights] recomputed from {n_total} classified {sport} games: {new_weights}', flush=True)


def _movement_value(profile, sport='MLB'):
    """0-1 weight for a stored movement profile label, or 0.5 (neutral) if
    the game has no profile yet (insufficient snapshot history) or this
    sport hasn't computed its own weights yet."""
    if not profile:
        return 0.5
    with _MOVEMENT_LOCK:
        w = _MOVEMENT_WEIGHTS.get(sport) or _default_movement_weights()
        return w.get(profile, 0.5)


# {sport: {profile: {'win_rate': pct|None, 'n': int, 'correction': logit_delta}}}
# The literal per-category win-rate + sample size (for display), plus a
# shrunk logit-space probability correction (for actually affecting the
# model) — same shape/shrinkage pattern as _CONS_CALIB/_recompute_
# consensus_calibration, just keyed by movement_profile instead of a
# consensus bucket. Separate from _MOVEMENT_WEIGHTS above (an ROI-blend
# still used by the Model Performance page's backtest table) since win-rate
# and ROI answer different questions and both are worth keeping.
_MOVEMENT_STATS = {}


def _recompute_movement_stats(sport='MLB'):
    """Real per-category win-rate + N, and the logit correction derived from
    it, from resolved GamePrediction rows. Mirrors _recompute_consensus_
    calibration's method exactly: correction = shrunk gap between the
    model's own average pick-probability and the bucket's actual win rate,
    isolating what the movement category adds beyond what the model already
    believed. n < MIN_N buckets still show a win-rate (for the chip) but
    keep correction at 0 (not enough history to trust adjusting live bets)."""
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.movement_profile.isnot(None),
            GamePrediction.home_prob.isnot(None),
        ).all()

    SHRINKAGE = 0.60
    MIN_N     = 5
    new_stats = {}
    for label in _MOVEMENT_PROFILES:
        bkt = [p for p in resolved if p.movement_profile == label]
        n = len(bkt)
        if n == 0:
            new_stats[label] = {'win_rate': None, 'n': 0, 'wins': 0, 'correction': 0.0}
            continue
        fav_home = [(p.home_prob or 0.5) >= 0.5 for p in bkt]
        wins = sum(1 for p, fh in zip(bkt, fav_home) if fh == bool(p.home_won))
        win_rate = wins / n
        if n < MIN_N:
            new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': 0.0}
            continue
        avg_model = sum((p.home_prob if fh else 1.0 - p.home_prob) for p, fh in zip(bkt, fav_home)) / n
        raw_corr   = _safe_logit(win_rate) - _safe_logit(avg_model)
        alpha      = min(n / 50.0, 1.0)
        correction = round(raw_corr * SHRINKAGE * alpha, 5)
        new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': correction}

    with _MOVEMENT_LOCK:
        _MOVEMENT_STATS[sport] = new_stats
    _save_calib_snapshot('movement_stats', sport, new_stats)

    _nonzero = {k: v for k, v in new_stats.items() if v['n']}
    print(f'[movement-stats] {sport} recomputed: {_nonzero}', flush=True)


def _movement_adjusted_prob(pick_prob, movement_profile, sport='MLB'):
    """Applies the movement category's logit correction to a pick
    probability — no-op (returns pick_prob unchanged) if the category has
    no profile, no stats yet, or hasn't cleared MIN_N. Mirrors
    _consensus_adjusted_prob's shape exactly."""
    if not movement_profile:
        return pick_prob
    with _MOVEMENT_LOCK:
        stat = (_MOVEMENT_STATS.get(sport) or {}).get(movement_profile)
    correction = (stat or {}).get('correction') or 0.0
    if not correction:
        return pick_prob
    return _sigmoid(_safe_logit(pick_prob) + correction)


def _movement_stat(movement_profile, sport='MLB'):
    """Jinja-accessible {'win_rate': pct|None, 'n': int, 'wins': int} for the
    MOVE bar — wins/n gives an exact record (e.g. "9-8") instead of a bare
    percentage, which reads as more precise than a small sample supports."""
    with _MOVEMENT_LOCK:
        stat = (_MOVEMENT_STATS.get(sport) or {}).get(movement_profile) or {}
    return {'win_rate': stat.get('win_rate'), 'n': stat.get('n', 0), 'wins': stat.get('wins', 0)}


app.jinja_env.globals['movement_stat'] = _movement_stat


# ── Day-of-week ML correction — same credibility-blended logit-correction
# method as _recompute_movement_stats (compare actual win rate to the
# model's OWN average predicted probability for that bucket, in logit
# space, shrunk by sample size), bucketed by weekday instead of movement
# shape. No classification/snapshot-history step needed — the weekday is
# just read off game_date. Namespaced separately from _MOVEMENT_STATS
# (shares its lock) so this addition can't perturb the already-shipped
# movement correction. ──────────────────────────────────────────────────
_DOW_STATS = {}


def _recompute_dow_stats(sport='MLB'):
  """Real per-weekday win-rate + N, and the logit correction derived from
  it, from resolved GamePrediction rows — pooled across all history (not
  just the current season) same as every other *_STATS recompute here, so
  an in-season hot/cold stretch can't look like a permanent weekday effect.
  n < MIN_N still shows a win-rate (for the chip) but keeps correction at 0."""
  with app.app_context():
    resolved = GamePrediction.query.filter(
        GamePrediction.sport == sport,
        GamePrediction.home_won.isnot(None),
        GamePrediction.home_prob.isnot(None),
    ).all()

  SHRINKAGE = 0.60
  MIN_N     = 5
  new_stats = {}
  for label in _DOW_LABELS:
    bkt = [p for p in resolved if _dow_label(p.game_date) == label]
    n = len(bkt)
    if n == 0:
      new_stats[label] = {'win_rate': None, 'n': 0, 'wins': 0, 'correction': 0.0}
      continue
    fav_home = [(p.home_prob or 0.5) >= 0.5 for p in bkt]
    wins = sum(1 for p, fh in zip(bkt, fav_home) if fh == bool(p.home_won))
    win_rate = wins / n
    if n < MIN_N:
      new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': 0.0}
      continue
    avg_model = sum((p.home_prob if fh else 1.0 - p.home_prob) for p, fh in zip(bkt, fav_home)) / n
    raw_corr   = _safe_logit(win_rate) - _safe_logit(avg_model)
    alpha      = min(n / 50.0, 1.0)
    correction = round(raw_corr * SHRINKAGE * alpha, 5)
    new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': correction}

  with _MOVEMENT_LOCK:
    _DOW_STATS[sport] = new_stats
  _save_calib_snapshot('dow_stats', sport, new_stats)

  _nonzero = {k: v for k, v in new_stats.items() if v['n']}
  print(f'[dow-stats] {sport} recomputed: {_nonzero}', flush=True)


def _dow_adjusted_prob(pick_prob, weekday, sport='MLB'):
  """Applies the weekday's logit correction to a pick probability —
  no-op if the sport has no stats yet or this weekday hasn't cleared
  MIN_N. Mirrors _movement_adjusted_prob's shape exactly."""
  if not weekday:
    return pick_prob
  with _MOVEMENT_LOCK:
    stat = (_DOW_STATS.get(sport) or {}).get(weekday)
  correction = (stat or {}).get('correction') or 0.0
  if not correction:
    return pick_prob
  return _sigmoid(_safe_logit(pick_prob) + correction)


def _dow_stat(weekday, sport='MLB'):
  """Jinja-accessible {'win_rate': pct|None, 'n': int, 'wins': int,
  'correction': logit delta} for the DOW chip and the Model page."""
  with _MOVEMENT_LOCK:
    stat = (_DOW_STATS.get(sport) or {}).get(weekday) or {}
  return {'win_rate': stat.get('win_rate'), 'n': stat.get('n', 0), 'wins': stat.get('wins', 0),
          'correction': stat.get('correction', 0.0)}


app.jinja_env.globals['dow_stat'] = _dow_stat


# ── Spread/Total movement — same taxonomy and machinery as ML movement
# above, kept in separate namespaced dicts/functions rather than
# generalizing the ML ones, so the already-shipped ML path can't be
# affected by this addition. ──────────────────────────────────────────────

def _recompute_spread_movement_profiles(sport='MLB'):
    """Same as _recompute_movement_profiles, for the spread market —
    classifies from odds_snapshot's home_spread_price/away_spread_price
    columns instead of home_odds/away_odds. Only meaningful for games that
    got a spread pick at all (spread_cover_prob set)."""
    import odds_history
    with app.app_context():
        preds = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.spread_cover_prob.isnot(None),
            GamePrediction.spread_movement_profile.is_(None),
        ).all()
        import odds_api as _oa
        odds_sport_key = _oa.SPORT_KEYS.get(sport.lower(), sport.lower())
        n_classified = 0
        for p in preds:
            pick_is_home = (p.spread_cover_prob or 0.5) >= 0.5
            game_start = None
            if p.game_time_utc:
                try:
                    game_start = datetime.fromisoformat(p.game_time_utc.replace('Z', '+00:00'))
                except Exception:
                    game_start = None
            profile, move_pct = odds_history.classify_spread_movement(
                odds_sport_key, p.home_team, p.away_team, pick_is_home, game_start)
            if profile:
                p.spread_movement_profile = profile
                p.spread_movement_pct = move_pct
                n_classified += 1
        if n_classified:
            db.session.commit()
    print(f'[spread-movement-profiles] classified {n_classified} new {sport} games '
          f'(of {len(preds)} missing a profile)', flush=True)


_SPREAD_MOVEMENT_STATS = {}


def _recompute_spread_movement_stats(sport='MLB'):
    """Same method as _recompute_movement_stats, graded against
    spread_covered/spread_cover_prob instead of home_won/home_prob. Pushes
    (spread_covered is None) are excluded from both the resolved set and n,
    same as they're excluded from spread_pick_roi."""
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.spread_covered.isnot(None),
            GamePrediction.spread_movement_profile.isnot(None),
            GamePrediction.spread_cover_prob.isnot(None),
        ).all()

    SHRINKAGE = 0.60
    MIN_N     = 5
    new_stats = {}
    for label in _MOVEMENT_PROFILES:
        bkt = [p for p in resolved if p.spread_movement_profile == label]
        n = len(bkt)
        if n == 0:
            new_stats[label] = {'win_rate': None, 'n': 0, 'wins': 0, 'correction': 0.0}
            continue
        pick_home = [(p.spread_cover_prob or 0.5) >= 0.5 for p in bkt]
        wins = sum(1 for p, ph in zip(bkt, pick_home) if ph == bool(p.spread_covered))
        win_rate = wins / n
        if n < MIN_N:
            new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': 0.0}
            continue
        avg_model = sum((p.spread_cover_prob if ph else 1.0 - p.spread_cover_prob) for p, ph in zip(bkt, pick_home)) / n
        raw_corr   = _safe_logit(win_rate) - _safe_logit(avg_model)
        alpha      = min(n / 50.0, 1.0)
        correction = round(raw_corr * SHRINKAGE * alpha, 5)
        new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': correction}

    with _MOVEMENT_LOCK:
        _SPREAD_MOVEMENT_STATS[sport] = new_stats
    _save_calib_snapshot('spread_movement_stats', sport, new_stats)
    _nonzero = {k: v for k, v in new_stats.items() if v['n']}
    print(f'[spread-movement-stats] {sport} recomputed: {_nonzero}', flush=True)


def _spread_movement_adjusted_prob(pick_prob, movement_profile, sport='MLB'):
    """Mirrors _movement_adjusted_prob, reading _SPREAD_MOVEMENT_STATS."""
    if not movement_profile:
        return pick_prob
    with _MOVEMENT_LOCK:
        stat = (_SPREAD_MOVEMENT_STATS.get(sport) or {}).get(movement_profile)
    correction = (stat or {}).get('correction') or 0.0
    if not correction:
        return pick_prob
    return _sigmoid(_safe_logit(pick_prob) + correction)


def _spread_movement_stat(movement_profile, sport='MLB'):
    """Jinja-accessible {'win_rate': pct|None, 'n': int, 'wins': int} for the
    Spread MOVE bar."""
    with _MOVEMENT_LOCK:
        stat = (_SPREAD_MOVEMENT_STATS.get(sport) or {}).get(movement_profile) or {}
    return {'win_rate': stat.get('win_rate'), 'n': stat.get('n', 0), 'wins': stat.get('wins', 0)}


app.jinja_env.globals['spread_movement_stat'] = _spread_movement_stat


# ── Day-of-week spread correction — mirrors _recompute_dow_stats, graded
# against spread_covered/spread_cover_prob instead of home_won/home_prob,
# same as _recompute_spread_movement_stats mirrors _recompute_movement_stats.
_SPREAD_DOW_STATS = {}


def _recompute_spread_dow_stats(sport='MLB'):
  with app.app_context():
    resolved = GamePrediction.query.filter(
        GamePrediction.sport == sport,
        GamePrediction.spread_covered.isnot(None),
        GamePrediction.spread_cover_prob.isnot(None),
    ).all()

  SHRINKAGE = 0.60
  MIN_N     = 5
  new_stats = {}
  for label in _DOW_LABELS:
    bkt = [p for p in resolved if _dow_label(p.game_date) == label]
    n = len(bkt)
    if n == 0:
      new_stats[label] = {'win_rate': None, 'n': 0, 'wins': 0, 'correction': 0.0}
      continue
    pick_home = [(p.spread_cover_prob or 0.5) >= 0.5 for p in bkt]
    wins = sum(1 for p, ph in zip(bkt, pick_home) if ph == bool(p.spread_covered))
    win_rate = wins / n
    if n < MIN_N:
      new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': 0.0}
      continue
    avg_model = sum((p.spread_cover_prob if ph else 1.0 - p.spread_cover_prob) for p, ph in zip(bkt, pick_home)) / n
    raw_corr   = _safe_logit(win_rate) - _safe_logit(avg_model)
    alpha      = min(n / 50.0, 1.0)
    correction = round(raw_corr * SHRINKAGE * alpha, 5)
    new_stats[label] = {'win_rate': round(win_rate * 100, 1), 'n': n, 'wins': wins, 'correction': correction}

  with _MOVEMENT_LOCK:
    _SPREAD_DOW_STATS[sport] = new_stats
  _save_calib_snapshot('spread_dow_stats', sport, new_stats)
  _nonzero = {k: v for k, v in new_stats.items() if v['n']}
  print(f'[spread-dow-stats] {sport} recomputed: {_nonzero}', flush=True)


def _spread_dow_adjusted_prob(pick_prob, weekday, sport='MLB'):
  """Mirrors _dow_adjusted_prob, reading _SPREAD_DOW_STATS."""
  if not weekday:
    return pick_prob
  with _MOVEMENT_LOCK:
    stat = (_SPREAD_DOW_STATS.get(sport) or {}).get(weekday)
  correction = (stat or {}).get('correction') or 0.0
  if not correction:
    return pick_prob
  return _sigmoid(_safe_logit(pick_prob) + correction)


def _spread_dow_stat(weekday, sport='MLB'):
  """Jinja-accessible {'win_rate': pct|None, 'n': int, 'wins': int,
  'correction': logit delta} for the Spread DOW chip and the Model page."""
  with _MOVEMENT_LOCK:
    stat = (_SPREAD_DOW_STATS.get(sport) or {}).get(weekday) or {}
  return {'win_rate': stat.get('win_rate'), 'n': stat.get('n', 0), 'wins': stat.get('wins', 0),
          'correction': stat.get('correction', 0.0)}


app.jinja_env.globals['spread_dow_stat'] = _spread_dow_stat


def _et_date(utc_str):
  """Convert a game's UTC ISO timestamp to its ET calendar date (YYYY-MM-DD).
  Night games (8pm+ ET) land past midnight UTC, so a raw UTC-string slice
  puts them on the wrong day — e.g. an 8:20pm ET Sunday kickoff is already
  00:20 UTC Monday. Every schedule builder (nfl_api, cfb_api) already
  buckets games by this same ET date; predictions must match or a game's
  stored game_date disagrees with the day it's actually displayed under."""
  if not utc_str:
    return ''
  try:
    from zoneinfo import ZoneInfo
    dt = datetime.fromisoformat(utc_str.replace('Z', '+00:00'))
    return dt.astimezone(ZoneInfo('America/New_York')).strftime('%Y-%m-%d')
  except ValueError:
    return ''


_DAY_NAV_RANGE = 3  # ±3 days from today, mirrors CFB/NFL's week-nav clamp

def _build_day_nav(offset):
    """Builds the prev/next day-nav context for the daily-schedule sports
    (MLB/NHL/NBA/WNBA) — same shape/purpose as cfb_api.build_week_schedule_context's
    week_ctx, but for a single ET calendar day instead of a week. `offset` is
    clamped to ±_DAY_NAV_RANGE days from today so browsing can't wander into
    schedule data these APIs don't reasonably serve."""
    offset = max(-_DAY_NAV_RANGE, min(_DAY_NAV_RANGE, offset))
    target = datetime.now(_ET) + timedelta(days=offset)
    date_display = _fmt(target, '%a, %b %-d')
    return {
        'offset':       offset,
        'date':         target.strftime('%Y-%m-%d'),
        'date_display': date_display,
        'is_today':     offset == 0,
        'prev_offset':  offset - 1 if offset > -_DAY_NAV_RANGE else None,
        'next_offset':  offset + 1 if offset < _DAY_NAV_RANGE else None,
    }


FAVORITE_SPORTS = ('NFL', 'CFB', 'NBA', 'WNBA', 'CBB', 'NHL', 'MLB')


def _load_favorites():
  s = Setting.query.first()
  try:
    data = json.loads((s.favorite_teams_json if s else '') or '{}')
  except (TypeError, ValueError):
    return {}
  if data == {}:
    # Never set: this is The Bear Den. Removing them later saves {"NFL": []}.
    return {'NFL': ['Chicago Bears']}
  return data if isinstance(data, dict) else {}


def _norm_team(name):
  return re.sub(r'[^a-z0-9]', '', (name or '').lower())


def _mark_favorites(days, sport):
  """Tag each game dict with is_favorite so templates can pull favorites into
  their own section. Matches on normalized full team name, also allowing a
  nickname-only source name (e.g. 'Avalanche' vs 'Colorado Avalanche')."""
  favs = [_norm_team(f) for f in (_load_favorites().get(sport) or []) if f]

  def _hit(team):
    n = _norm_team((team or {}).get('name'))
    return bool(n) and any(n == f or f.endswith(n) or n.endswith(f) for f in favs)

  for day in (days or []):
    for game in day.get('games', []):
      game['is_favorite'] = bool(favs) and (_hit(game.get('home')) or _hit(game.get('away')))


def _fetch_predictions_map(schedule, sport):
  """Batch-loads this request's GamePrediction rows in one query instead of
  one query per game (the N+1 pattern _upsert_predictions/_attach_graded_results
  used to hit on every schedule-page load) — keyed by the same
  (game_date, home_team, away_team) tuple those lookups use."""
  dates = set()
  for day in (schedule or []):
    for game in day.get('games', []):
      d = _et_date(game.get('game_time_utc') or '')
      if d:
        dates.add(d)
  if not dates:
    return {}
  rows = GamePrediction.query.filter(
      GamePrediction.sport == sport,
      GamePrediction.game_date.in_(dates),
  ).all()
  return {(p.game_date, p.home_team, p.away_team): p for p in rows}


# ── Totals (O/U): tracking only ──────────────────────────────────────────────
# Totals were dropped 2026-10-23 (no model beat a flat default in any sport)
# and restored 2026-11-05 purely for tracking: GamePrediction's total_*
# columns and the paper ledger grade the model's over/under side, but a
# total never earns a ★ or a recommendation (_best_market_pick ignores it).
# Residual sigma per sport from each model's one-time calibration fit; CBB's
# 17.4 is the walk-forward 2025-26 residual of cbb_rating's raw total
# (n=5,751, raw total already calibrated: MAE 13.8, vs DraftKings' close 13.3).
_TOTAL_SIGMA = {sport: c[2] for mod in (bball_total_model, football_total_model,
                                          hockey_total_model, mlb_total_model)
                for sport, c in mod.CALIBRATION.items()}
_TOTAL_SIGMA['CBB'] = 17.4


def _total_projection(game):
  """Model's projected combined score for a game, or None."""
  tm = game.get('total_model') or {}
  if tm.get('total_projection') is not None:
    return tm['total_projection']
  model = game.get('model') or {}
  if model.get('proj_home_pts') is not None and model.get('proj_away_pts') is not None:
    return round(model['proj_home_pts'] + model['proj_away_pts'], 1)   # CBB efficiency rating
  return None


def _total_over_prob(sport, projection, line):
  """P(combined score > line), normal approximation around the projection."""
  sigma = _TOTAL_SIGMA.get(sport)
  if projection is None or line is None or not sigma:
    return None
  return 0.5 * (1 + math.erf((projection - line) / sigma / math.sqrt(2)))


def _paper_leans(game, sport):
  """The model's side in each market for one Preview game, unfiltered: the
  positive-edge moneyline side and the positive-edge spread side (cover
  probability as _best_market_pick computes it; spread_proxy's
  outside spread_model.VALIDATED_SPORTS). Returns
  {'ml': lean|None, 'spread': lean|None} with paper_ledger.lean() fields plus
  a display label."""
  model = game.get('model') or {}
  odds  = game.get('odds') or {}
  home  = game.get('home') or {}
  away  = game.get('away') or {}
  abbr  = {'home': home.get('abbrev') or home.get('abbr') or '',
           'away': away.get('abbrev') or away.get('abbr') or ''}
  out = {'ml': None, 'spread': None, 'total': None}

  h_odds, a_odds = odds.get('home_best'), odds.get('away_best')
  p_home = model.get('final_home_prob') if 'final_home_prob' in model else model.get('home_prob')
  vf_h = paper_ledger.vig_free(h_odds, a_odds)
  if p_home is not None and vf_h is not None:
    side = 'home' if p_home >= vf_h else 'away'
    lean = paper_ledger.lean('ml', side, p_home if side == 'home' else 1 - p_home,
                             h_odds if side == 'home' else a_odds,
                             a_odds if side == 'home' else h_odds)
    if lean:
      lean['label'] = f"{abbr[side]} ML"
      out['ml'] = lean

  home_spread = odds.get('home_spread')
  hp, ap = odds.get('home_spread_price'), odds.get('away_spread_price')
  if model and home_spread is not None and hp is not None and ap is not None:
    home_cover = _effective_spread_cover_prob(sport, model, model.get('factors'), home_spread)
    if home_cover is None and model.get('home_prob') is not None:
      # Not a validated spread sport: no live spread pick, but still log the
      # side spread_proxy favors (the same cover prob GamePrediction grades
      # as spread_cover_prob) so the paper record covers every market.
      home_cover = spread_proxy.cover_prob(sport, model['home_prob'], home_spread)
    vf_sh = paper_ledger.vig_free(hp, ap)
    if home_cover is not None and vf_sh is not None:
      # Side with the edge over the vig-free price, like the ML lean above —
      # not the side above 50%, which on a ±1.5 puck/run line is always the
      # +1.5 side at about -200 whatever the model thinks.
      side = 'home' if home_cover >= vf_sh else 'away'
      prob = home_cover if side == 'home' else 1 - home_cover
      prob = _spread_movement_adjusted_prob(prob, game.get('spread_movement_profile'), sport)
      prob = _spread_dow_adjusted_prob(prob, game.get('dow'), sport)
      line = paper_ledger.side_line(home_spread, side)
      lean = paper_ledger.lean('spread', side, prob,
                               hp if side == 'home' else ap,
                               ap if side == 'home' else hp, line=line)
      if lean:
        lean['label'] = f"{abbr[side]} {'+' if line > 0 else ''}{line:g}"
        out['spread'] = lean

  line = odds.get('total_line')
  o_odds, u_odds = odds.get('over_odds'), odds.get('under_odds')
  over_p = _total_over_prob(sport, _total_projection(game), line)
  if over_p is not None and o_odds is not None and u_odds is not None:
    side = 'over' if over_p >= 0.5 else 'under'
    lean = paper_ledger.lean('total', side, over_p if side == 'over' else 1 - over_p,
                             o_odds if side == 'over' else u_odds,
                             u_odds if side == 'over' else o_odds, line=line)
    if lean:
      lean['label'] = f"{'O' if side == 'over' else 'U'} {line:g}"
      out['total'] = lean
  return out


def _fetch_paper_map(sport, dates):
  if not dates:
    return {}
  rows = PaperPick.query.filter(PaperPick.sport == sport, PaperPick.game_date.in_(dates)).all()
  return {(r.game_date, r.home_team, r.away_team, r.market, r.snapshot): r for r in rows}


def _capture_paper_picks(sport, game, pred, pick, paper, now):
  """Write any paper snapshots that are due for this Preview game. Each
  (market, snapshot) is written once and never updated: 'first_rec' on the
  first refresh where pick (the live ★) exists, for that market only;
  't60' for every market with a lean, on the first refresh inside an hour
  of start. Returns True if anything was added."""
  key = (pred.game_date, pred.home_team, pred.away_team)
  want = []
  if pick and (key + (pick['market'], 'first_rec')) not in paper:
    want.append((pick['market'], 'first_rec'))
  if paper_ledger.t60_due(pred.game_time_utc or game.get('game_time_utc'), now):
    want += [(m, 't60') for m in paper_ledger.MARKETS if (key + (m, 't60')) not in paper]
  if not want:
    return False
  leans = _paper_leans(game, sport)
  added = False
  for market, snap in want:
    lean = leans.get(market)
    if not lean:
      continue
    if snap == 'first_rec' and lean['side'] != pick['side']:
      continue   # shouldn't happen (same probabilities), but never log a side we didn't star
    row = PaperPick(
        sport=sport, game_date=pred.game_date, home_team=pred.home_team, away_team=pred.away_team,
        game_time_utc=pred.game_time_utc or game.get('game_time_utc') or '',
        market=market, snapshot=snap, side=lean['side'], label=lean['label'], line=lean['line'],
        odds=lean['odds'], other_odds=lean['other_odds'], model_prob=lean['model_prob'],
        market_prob=lean['market_prob'], edge=lean['edge'], kelly=lean['kelly'],
        recommended=bool(pick and pick['market'] == market and pick['side'] == lean['side']),
        captured_at=now,
        minutes_before=paper_ledger.minutes_to_start(pred.game_time_utc or game.get('game_time_utc'), now))
    db.session.add(row)
    paper[key + (market, snap)] = row
    added = True
  return added


def _settle_paper_pick(row, pred, started, now):
  """Close (once the game has started) and grade (once it has a score) one
  PaperPick from its GamePrediction. The close is the prediction's last
  pregame line: home_odds/spread_* stop refreshing when status leaves
  Preview. Returns True if the row changed."""
  changed = False
  if row.close_odds is None and (started or pred.home_score is not None):
    if row.market == 'ml':
      c_side, c_other, c_line = ((pred.home_odds, pred.away_odds, None) if row.side == 'home'
                                 else (pred.away_odds, pred.home_odds, None))
    elif row.market == 'total':
      c_side, c_other = ((pred.total_over_price, pred.total_under_price) if row.side == 'over'
                         else (pred.total_under_price, pred.total_over_price))
      c_line = pred.total_pick_line
    else:
      c_side, c_other = ((pred.spread_home_price, pred.spread_away_price) if row.side == 'home'
                         else (pred.spread_away_price, pred.spread_home_price))
      c_line = paper_ledger.side_line(pred.spread_pick_line, row.side)
    if c_side is not None:
      row.close_odds, row.close_other_odds, row.close_line = c_side, c_other, c_line
      row.clv_prob, row.clv_pts = paper_ledger.clv(row.market, row.line, row.odds, row.other_odds,
                                                   c_line, c_side, c_other, side=row.side)
      changed = True
  if row.result is None and pred.home_score is not None and pred.away_score is not None:
    result, profit = paper_ledger.grade(row.market, row.side, row.line, row.odds,
                                        pred.home_score, pred.away_score)
    if result:
      row.result, row.profit, row.graded_at = result, profit, now
      changed = True
  return changed


def _settle_all_paper_picks():
  """DB-only sweep for paper picks whose game was graded outside a schedule
  refresh (e.g. _resolve_pending_outcomes). Commits."""
  now = datetime.now(timezone.utc)
  rows = PaperPick.query.filter(PaperPick.result.is_(None)).all()
  if not rows:
    return
  changed = False
  keys = {(r.sport, r.game_date, r.home_team, r.away_team) for r in rows}
  preds = {}
  for sport, date in {(k[0], k[1]) for k in keys}:
    for p in GamePrediction.query.filter_by(sport=sport, game_date=date).all():
      preds[(p.sport, p.game_date, p.home_team, p.away_team)] = p
  for r in rows:
    pred = preds.get((r.sport, r.game_date, r.home_team, r.away_team))
    if pred is not None and pred.home_score is not None:
      changed |= _settle_paper_pick(r, pred, True, now)
  if changed:
    try:
      db.session.commit()
    except Exception:
      db.session.rollback()


def _upsert_predictions(schedule, sport='MLB'):
  """Save model predictions and record outcomes for completed games."""
  now = datetime.now(timezone.utc)
  changed = False
  preds = _fetch_predictions_map(schedule, sport)
  paper = _fetch_paper_map(sport, {k[0] for k in preds} | {
      _et_date(g.get('game_time_utc') or '') for d in (schedule or []) for g in d.get('games', [])} - {''})
  for day in (schedule or []):
    for game in day.get('games', []):
      # NFL preseason (nfl_api.build_schedule_context tags is_preseason from
      # ESPN's season.type) is still shown live but never tracked here —
      # backup-heavy, min-effort results would corrupt regular-season
      # accuracy/calibration on the Model Performance page. .get() is False
      # for MLB/NHL games, which don't set this key.
      if game.get('is_preseason'):
        continue
      model     = game.get('model')
      wx        = game.get('weather') or {}
      has_wind  = wx.get('wind_mph') is not None
      # Skip games we have nothing to record for
      if not model and not has_wind:
        continue
      status    = game.get('status', 'Preview')
      game_date = _et_date(game.get('game_time_utc') or '')
      home_name = (game.get('home') or {}).get('name', '')
      away_name = (game.get('away') or {}).get('name', '')
      if not game_date or not home_name or not away_name:
        continue
      # A schedule carrying a junk date (164 NFL/CFB rows dated 1993-01-31
      # appeared on 2026-11-17) would log predictions that pollute every
      # season stat; real games are always within about a year of today.
      if abs((now.date() - datetime.strptime(game_date, '%Y-%m-%d').date()).days) > 400:
        continue

      odds = game.get('odds') or {}
      pred = preds.get((game_date, home_name, away_name))

      if pred is None:
        pred = GamePrediction(
            sport=sport, game_date=game_date,
            game_time_utc=game.get('game_time_utc', ''),
            home_team=home_name, away_team=away_name,
        )
        db.session.add(pred)
        preds[(game_date, home_name, away_name)] = pred

      # Refresh prediction while game hasn't started
      if pred.home_won is None and status == 'Preview':
        if model:
          pred.home_prob    = model.get('home_prob')
          pred.away_prob    = model.get('away_prob')
          pred.model_raw_prob = model.get('raw_prob', model.get('home_prob'))
          new_h_odds        = odds.get('home_best')
          new_a_odds        = odds.get('away_best')
          # Capture opening odds the first time we see valid odds for this game.
          # Prefer the true market opening from odds_history snapshot; fall back to current.
          if new_h_odds and pred.opening_home_odds is None:
            pred.opening_home_odds = odds.get('opening_home') or new_h_odds
            pred.opening_away_odds = odds.get('opening_away') or new_a_odds
          pred.home_odds    = new_h_odds
          pred.away_odds    = new_a_odds
          pred.factors_json = json.dumps(model.get('factors', []))
          edge = _pick_edge_pct(pred.home_prob, pred.home_odds, pred.away_odds)
          if edge is not None:
            pred.edge_pct = edge

          spread_line = odds.get('home_spread')
          if spread_line is not None:
            pred.spread_pick_line  = spread_line
            pred.spread_home_price = odds.get('home_spread_price')
            pred.spread_away_price = odds.get('away_spread_price')
            pred.spread_cover_prob = spread_proxy.cover_prob(sport, pred.home_prob, spread_line)
            # Blended-ensemble spread TRACKING (parallel, not a replacement —
            # see GamePrediction.blended_spread_cover_prob's comment). Only
            # populated where model['ensemble_margin'] exists (NBA/WNBA —
            # NFL's player model has no margin signal to blend).
            pred.blended_spread_cover_prob = _margin_cover_prob(
                sport, model.get('ensemble_margin'), spread_line)

          # Market total + the model's over/under side, tracking only (see
          # _TOTAL_SIGMA). The NFL combined projection's QB fit also uses the
          # market-implied team total, i.e. total/2 -/+ spread/2.
          total_line = odds.get('total_line')
          if total_line is not None:
            pred.total_pick_line = total_line
            pred.total_over_price  = odds.get('over_odds')
            pred.total_under_price = odds.get('under_odds')
            pred.total_proj        = _total_projection(game)
            pred.total_over_prob   = _total_over_prob(sport, pred.total_proj, total_line)
            if game.get('total_inputs'):
              pred.total_inputs_json = json.dumps(game['total_inputs'], default=str)

        # Freeze whatever _best_market_pick currently says about this game —
        # see GamePrediction.rec_market's comment. Recomputed every cycle
        # while still Preview (tracks line movement right up to puck/tip/
        # kickoff), then never touched again once status leaves Preview.
        pick = _best_market_pick(game)
        pred.rec_market    = pick['market']    if pick else None
        pred.rec_side      = pick['side']      if pick else None
        pred.rec_abbr      = pick['abbr']      if pick else None
        pred.rec_label     = pick['label']     if pick else None
        pred.rec_edge      = pick['edge']      if pick else None
        pred.rec_kelly     = pick['kelly']     if pick else None
        pred.rec_amer_odds = pick['amer_odds'] if pick else None
        pred.rec_ev_pct    = pick['ev_pct']    if pick else None
        pred.rec_pick_rank = pick['pick_rank'] if pick else None
        pred.rec_pips      = pick['pips']      if pick else None
        if model:
          _capture_paper_picks(sport, game, pred, pick, paper, now)

        if has_wind and pred.wind_mph is None:
          pred.wind_mph = wx['wind_mph']
          pred.wind_dir = wx.get('wind_dir')
        changed = True

      # Backfill the blended-ensemble spread/total TRACKING fields even for
      # an already-resolved prediction (pred.home_won already set) — these
      # are NEW columns added after this app already had months of
      # predictions sitting with pred.home_won set, so the Preview-gated
      # block above (which only ever runs ONCE, before a game starts) never
      # gets a chance to fill them in for anything predicted before today.
      # Purely additive: only fills a field that's still None, never
      # overwrites an already-graded value, and doesn't touch home_prob/
      # spread_cover_prob/etc. (those stay frozen at prediction time, same
      # as always).
      if model and pred.blended_spread_cover_prob is None and pred.spread_pick_line is not None:
        pred.blended_spread_cover_prob = _margin_cover_prob(
            sport, model.get('ensemble_margin'), pred.spread_pick_line)
        if pred.blended_spread_cover_prob is not None:
          changed = True

      # Grade the blended fields too, independent of whether pred.home_won
      # was already set long before these columns existed — the team-only
      # resolution block below only ever fires once (pred.home_won is None
      # gate), so a blended field backfilled above on an already-resolved
      # game would otherwise sit ungraded forever.
      if (status == 'Final' and pred.home_score is not None and pred.away_score is not None
          and pred.blended_spread_cover_prob is not None and pred.blended_spread_covered is None
          and pred.spread_pick_line is not None):
        margin       = pred.home_score - pred.away_score
        cover_target = -pred.spread_pick_line
        if margin == cover_target:
          pred.blended_spread_pick_roi = 0.0
        else:
          pred.blended_spread_covered = margin > cover_target
          b_pick_home    = pred.blended_spread_cover_prob >= 0.5
          b_pick_correct = (b_pick_home == pred.blended_spread_covered)
          b_price = pred.spread_home_price if b_pick_home else pred.spread_away_price
          if b_price:
            try:
              o = int(b_price)
              profit = o / 100.0 if o > 0 else 100.0 / (-o)
              pred.blended_spread_pick_roi = round(profit if b_pick_correct else -1.0, 4)
            except (TypeError, ValueError):
              pass
        changed = True

      # Capture closing odds once game goes Live — best approximation of closing line
      if pred.home_won is None and status == 'Live' and pred.closing_home_odds is None:
        if odds.get('home_best') is not None:
          pred.closing_home_odds = odds.get('home_best')
          pred.closing_away_odds = odds.get('away_best')
          # CLV: how much closing implied prob moved toward our pick vs opening
          if pred.home_odds and pred.away_odds:
            vf_open_h, vf_open_a   = _vig_free_implied(pred.home_odds, pred.away_odds)
            vf_close_h, vf_close_a = _vig_free_implied(pred.closing_home_odds, pred.closing_away_odds)
            if vf_open_h and vf_close_h:
              fav_home   = (pred.home_prob or 0.5) >= 0.5
              open_pick  = vf_open_h  if fav_home else vf_open_a
              close_pick = vf_close_h if fav_home else vf_close_a
              pred.pick_clv = round((close_pick - open_pick) * 100, 2)
          changed = True

      # Record outcome once game is Final
      if status == 'Final' and pred.home_won is None:
        try:
          h = int(game['home'].get('score') or -1)
          a = int(game['away'].get('score') or -1)
          if h >= 0 and a >= 0:
            pred.home_won       = (h > a)
            pred.home_score     = h
            pred.away_score     = a
            pred.outcome_set_at = now
            # ROI per unit for the model's pick
            fav_home   = (pred.home_prob or 0.5) >= 0.5
            pick_odds  = pred.home_odds if fav_home else pred.away_odds
            if pick_odds:
              try:
                o = int(pick_odds)
                profit = o / 100.0 if o > 0 else 100.0 / (-o)
                model_won = fav_home == pred.home_won
                pred.pick_roi = round(profit if model_won else -1.0, 4)
              except (TypeError, ValueError):
                pass

            if pred.spread_pick_line is not None:
              margin       = h - a
              cover_target = -pred.spread_pick_line
              if margin == cover_target:
                pred.spread_pick_roi = 0.0   # push; spread_covered stays None
              else:
                pred.spread_covered = margin > cover_target   # did HOME cover
                # Edge side vs the vig-free price (0.5 when prices are
                # missing or -110/-110), as _best_market_pick picks it.
                vf_h, _ = _vig_free_implied(pred.spread_home_price, pred.spread_away_price)
                pick_home    = (pred.spread_cover_prob or 0.5) >= (vf_h if vf_h is not None else 0.5)
                pick_correct = (pick_home == pred.spread_covered)
                price = pred.spread_home_price if pick_home else pred.spread_away_price
                if price:
                  try:
                    o = int(price)
                    profit = o / 100.0 if o > 0 else 100.0 / (-o)
                    pred.spread_pick_roi = round(profit if pick_correct else -1.0, 4)
                  except (TypeError, ValueError):
                    pass

              # Blended-ensemble spread TRACKING — graded the same way as
              # above, just off blended_spread_cover_prob (None for NFL,
              # which has no margin signal to blend — this is a no-op there).
              if pred.blended_spread_cover_prob is not None:
                if margin == cover_target:
                  pred.blended_spread_pick_roi = 0.0   # push
                else:
                  pred.blended_spread_covered = margin > cover_target
                  b_pick_home    = pred.blended_spread_cover_prob >= 0.5
                  b_pick_correct = (b_pick_home == pred.blended_spread_covered)
                  b_price = pred.spread_home_price if b_pick_home else pred.spread_away_price
                  if b_price:
                    try:
                      o = int(b_price)
                      profit = o / 100.0 if o > 0 else 100.0 / (-o)
                      pred.blended_spread_pick_roi = round(profit if b_pick_correct else -1.0, 4)
                    except (TypeError, ValueError):
                      pass

            if pred.total_pick_line is not None:
              pred.total_actual = h + a
              if h + a == pred.total_pick_line:
                pred.total_pick_roi = 0.0   # push; total_went_over stays None
              else:
                pred.total_went_over = h + a > pred.total_pick_line
                if pred.total_over_prob is not None:
                  pick_over = pred.total_over_prob >= 0.5
                  b = paper_ledger.payout(pred.total_over_price if pick_over else pred.total_under_price)
                  if b is not None:
                    pred.total_pick_roi = round(b if pick_over == pred.total_went_over else -1.0, 4)

            changed = True
        except (TypeError, ValueError):
          pass

      # Paper ledger: close at first sight of the game underway, grade at Final.
      if status in ('Live', 'Final'):
        for m in paper_ledger.MARKETS:
          for snap in paper_ledger.SNAPSHOTS:
            row = paper.get((game_date, home_name, away_name, m, snap))
            if row is not None and row.result is None:
              changed |= _settle_paper_pick(row, pred, True, now)

  if changed:
    try:
      db.session.commit()
    except Exception:
      db.session.rollback()


def _attach_graded_results(schedule, sport):
  """For each Final game, attach game['graded'] with the ML/spread/total
  pick + win/loss so the schedule page can show tinted result chips instead
  of the pre-game market-vs-model chips. Reads the already-graded
  GamePrediction row (written by _upsert_predictions) rather than
  recomputing win/cover/over from scratch here, so this always agrees with
  the Model Performance page's numbers."""
  preds = _fetch_predictions_map(schedule, sport)
  for day in (schedule or []):
    for game in day.get('games', []):
      if game.get('status') != 'Final':
        continue
      game_date = _et_date(game.get('game_time_utc') or '')
      home_obj  = game.get('home') or {}
      away_obj  = game.get('away') or {}
      home_name = home_obj.get('name', '')
      away_name = away_obj.get('name', '')
      if not game_date or not home_name or not away_name:
        continue
      pred = preds.get((game_date, home_name, away_name))
      if pred is None or pred.home_won is None:
        continue
      home_ab = home_obj.get('abbrev') or home_obj.get('abbr') or ''
      away_ab = away_obj.get('abbrev') or away_obj.get('abbr') or ''
      graded = {}

      if pred.home_prob is not None:
        fav_home = pred.home_prob >= 0.5
        graded['ml'] = {
            'side': home_ab if fav_home else away_ab,
            'won':  bool(pred.pick_roi is not None and pred.pick_roi > 0),
        }

      if pred.spread_pick_line is not None and pred.spread_pick_roi is not None:
        pick_home = (pred.spread_cover_prob or 0.5) >= 0.5
        line_val  = pred.spread_pick_line if pick_home else -pred.spread_pick_line
        graded['spread'] = {
            'side': f"{home_ab if pick_home else away_ab} {'+' if line_val > 0 else ''}{line_val:g}",
            'won':  None if pred.spread_pick_roi == 0.0 else (pred.spread_pick_roi > 0),
        }

      game['graded'] = graded





def _naive(dt):
  """Strip timezone so naive and aware datetimes compare cleanly."""
  if dt is None:
    return datetime(1970, 1, 1)
  return dt.replace(tzinfo=None) if dt.tzinfo else dt




def compute_chart_data(closed_bets):
  sorted_bets = sorted(closed_bets, key=lambda b: _naive(b.closed_at))

  # 1. Cumulative P&L over time
  cum_pl, running = [], 0.0
  for b in sorted_bets:
    running += b.profit
    cum_pl.append({'x': _naive(b.closed_at).strftime('%m/%d'), 'y': round(running, 2)})

  # 2 & 3. By sport and by bet type
  by_sport = defaultdict(lambda: {'wins': 0, 'losses': 0, 'profit': 0.0})
  by_type  = defaultdict(lambda: {'wins': 0, 'losses': 0})
  for b in closed_bets:
    s = (b.sport    or 'Other').strip() or 'Other'
    t = (b.bet_type or 'Other').strip() or 'Other'
    key = 'wins' if b.outcome == 'win' else 'losses'
    by_sport[s][key] += 1
    by_sport[s]['profit'] = round(by_sport[s]['profit'] + b.profit, 2)
    by_type[t][key] += 1

  # 4. 7-day activity
  now = datetime.now(timezone.utc).replace(tzinfo=None)
  day_labels = [(now - timedelta(days=i)).strftime('%m/%d') for i in range(6, -1, -1)]
  daily = {d: 0 for d in day_labels}
  for b in closed_bets:
    label = _naive(b.closed_at).strftime('%m/%d')
    if label in daily:
      daily[label] += 1

  # 5. Expected vs actual win rate by sport
  ev = defaultdict(lambda: {'prob_sum': 0.0, 'count': 0, 'wins': 0})
  for b in closed_bets:
    s = (b.sport or 'Other').strip() or 'Other'
    ev[s]['prob_sum'] += (b.prob or 0.0)
    ev[s]['count']    += 1
    if b.outcome == 'win':
      ev[s]['wins'] += 1
  ev_cmp = {
    s: {
      'expected': round(v['prob_sum'] / v['count'] * 100, 1) if v['count'] else 0,
      'actual':   round(v['wins']     / v['count'] * 100, 1) if v['count'] else 0,
      'count':    v['count'],
    }
    for s, v in ev.items()
  }

  # 6. Calibration: predicted probability bucket → actual win rate
  calib_buckets = defaultdict(lambda: {'total': 0, 'wins': 0})
  for b in closed_bets:
    prob = b.prob or 0.5
    bucket = round(round(prob / 0.05) * 0.05, 2)
    bucket = max(0.05, min(0.95, bucket))
    calib_buckets[bucket]['total'] += 1
    if b.outcome == 'win':
      calib_buckets[bucket]['wins'] += 1

  calibration = sorted([
    {
      'prob':   round(k * 100, 0),
      'actual': round(v['wins'] / v['total'] * 100, 1),
      'count':  v['total'],
    }
    for k, v in calib_buckets.items() if v['total'] >= 2
  ], key=lambda x: x['prob'])

  # 7. CLV over time — individual values + running average
  clv_points = []
  running_clv = 0.0
  for b in sorted_bets:
    if b.clv is not None:
      running_clv += b.clv
      n = len(clv_points) + 1
      clv_points.append({
        'x':    _naive(b.closed_at).strftime('%m/%d'),
        'clv':  b.clv,
        'avg':  round(running_clv / n, 2),
        'name': b.name,
      })

  return {
    'cumulative_pl': cum_pl,
    'by_sport':      {s: dict(v) for s, v in by_sport.items()},
    'by_type':       {t: dict(v) for t, v in by_type.items()},
    'daily':         {'labels': day_labels, 'counts': [daily[d] for d in day_labels]},
    'ev_comparison': ev_cmp,
    'calibration':   calibration,
    'clv':           clv_points,
  }


# Routes
_SPORT_ODDS_KEY = {'MLB': 'baseball_mlb', 'NHL': 'icehockey_nhl', 'NFL': 'americanfootball_nfl', 'CFB': 'americanfootball_ncaaf', 'NBA': 'basketball_nba', 'WNBA': 'basketball_wnba', 'CBB': 'basketball_ncaab'}

_LIVE_SCORE_FETCHERS = {
    'MLB': mlb_api.get_live_scores, 'NHL': nhl_api.get_live_scores,
    'NFL': nfl_api.get_live_scores, 'CFB': cfb_api.get_live_scores,
    'NBA': nba_api.get_live_scores, 'WNBA': wnba_api.get_live_scores,
    'CBB': cbb_api.get_live_scores,
}

_GAME_KEY_TS_STRIP = re.compile(r'_\d{4}-\d{2}-\d{2}T\d{2}$')






def _as_decimal_odds(odds):
    """Coerce a stored/entered price to decimal odds. Decimal odds never reach
    100, so a value at/above +100 or at/below -100 is American and gets converted
    (a hand-typed -210 in a Decimal Odds field otherwise yields a negative return)."""
    odds = float(odds)
    if odds >= 100:
        return round(1 + odds / 100, 4)
    if odds <= -100:
        return round(1 + 100 / -odds, 4)
    return odds


@app.template_filter('american_odds')
def _american_odds_filter(odds):
    """Decimal odds -> American, for prefilling the edit-bet odds field."""
    decimal = _as_decimal_odds(odds)
    if not decimal or decimal <= 1:
        return None
    if decimal >= 2.0:
        return int(round((decimal - 1) * 100))
    return int(round(-100 / (decimal - 1)))




@app.template_filter('sigmoid_pct')
def _sigmoid_pct_filter(logit):
    """Converts a summed logit (sum of a game's factor contributions) into the
    home win probability that logit implies, as a 0-100 percent — lets the
    factors panel show what its own displayed factors add up to, independent
    of any post-hoc market-shrink applied to the model's headline home_prob."""
    return round(100 / (1 + math.exp(-logit)), 1)


app.jinja_env.globals['spread_implied_margin'] = spread_proxy.implied_margin
app.jinja_env.globals['spread_cover_prob'] = spread_proxy.cover_prob
app.jinja_env.globals['spread_validated'] = spread_proxy.is_validated
app.jinja_env.globals['vig_free_pair'] = _vig_free_implied

# Sanity cap on a fetched spread's size, by sport — low-scoring sports have a
# tight realistic band (MLB run lines are ~1.5, occasionally 2.5 for a big
# pitching mismatch; NHL puck lines are almost always 1.5) so a double-digit
# value there is bad upstream data (e.g. a team-name mismatch in
# odds_api._espn_spread grabbing the wrong outcome), not a real market
# line, and offering a bet on it would let a bogus spread get recorded as a
# real one (see the +13.5 MLB "run line" bug this guards against). Sports
# with legitimately wide spreads (NFL/CFB/NBA/WNBA) are left uncapped.
_SPREAD_SANITY_CAP = {'MLB': 3.5, 'NHL': 3.5}


def spread_is_sane(sport, home_spread):
    """False if home_spread is outside the realistic band for this sport —
    gates whether the Spread bet-type row/buttons render at all."""
    if home_spread is None:
        return False
    cap = _SPREAD_SANITY_CAP.get((sport or '').upper())
    return cap is None or abs(home_spread) <= cap


app.jinja_env.globals['spread_is_sane'] = spread_is_sane

# spread_model.py — real from-scratch margin regression (see its docstring),
# now the live source for the Spread chip/bet row, replacing the spread_proxy
# calls above wherever a real game.model.factors list is available. The
# spread_proxy globals stay registered (backfill_spread_accuracy.py and any
# historical-row math still reference spread_proxy directly by import).
app.jinja_env.globals['spread_model_margin'] = spread_model.predict_margin
app.jinja_env.globals['spread_model_cover_prob'] = spread_model.cover_prob
app.jinja_env.globals['spread_model_validated'] = spread_model.is_validated
app.jinja_env.globals['spread_model_factor_rows'] = spread_model.weighted_factors
app.jinja_env.globals['spread_best_margin'] = spread_model.best_margin
app.jinja_env.globals['spread_best_source'] = spread_model.best_source

def _effective_spread_cover_prob(sport, model, factors, home_spread):
    """P(home covers home_spread) for actual spread picks/grading. Only
    spread_model.py's own fitted factor regression, and only where it's
    proven out (spread_model.VALIDATED_SPORTS, empty since 2026-11-10) — every other
    sport returns None here, so it can never earn the ★/recommendation
    slot off spread. The NBA/WNBA ensemble-margin fallback that used to
    live here (live-wired 2026-10-06 on a 2-game backtest) is now reverted:
    it was producing a steady stream of 'STRONG' spread picks with no real
    out-of-sample track record behind them. The ensemble margin itself is
    still computed and still fed into the parallel blended_spread_cover_prob
    TRACKING columns (_upsert_predictions, below) so the sample keeps
    accumulating — this only stops it from driving live picks before it's
    actually validated."""
    if spread_model.is_validated(sport) and factors and home_spread is not None:
        return spread_model.cover_prob(sport, factors, home_spread)
    return None


def _margin_cover_prob(sport, margin, home_spread_line):
    """P(home covers home_spread_line) from a raw point-margin projection —
    used only for the blended-ensemble spread TRACKING columns (see
    GamePrediction.blended_spread_cover_prob), where nba_ensemble_model.py/
    wnba_ensemble_model.py's margin blend already produces a real point
    margin directly. Unlike spread_proxy.cover_prob (which has to reverse-
    engineer an implied margin from a win probability first, since that's
    all spread_proxy ever had to work with), this skips that step — reuses
    spread_model.py's own fitted sigma per sport (same game-margin scale)
    rather than fitting a separate one just for this tracking column.
    Returns None if margin/spread_line are missing or this sport has no
    spread_model fit at all (e.g. NFL's player model has no margin to blend,
    so model['ensemble_margin'] is never set there and this is never called
    with a real margin for NFL)."""
    if margin is None or home_spread_line is None:
        return None
    coeffs = spread_model.COEFFS.get(sport)
    if not coeffs:
        return None
    sigma = coeffs.get('sigma')
    if not sigma or sigma <= 0:
        return None
    z = (margin - (-home_spread_line)) / sigma
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _chip_track_pos(pct):
    """Clamp/zoom a 0-100 percentage into the market-chip track's visible
    3-97 range, centered on the 30-70 band where real game probabilities
    live — a 73% favorite should read as clearly right-of-center, not
    barely nudged off the 50 mark. Plain float, not a Jinja macro (macros
    return Markup strings, which can't be subtracted for track-gap math)."""
    return max(3.0, min(97.0, (pct - 30) / 40 * 100))


app.jinja_env.globals['chip_track_pos'] = _chip_track_pos


def _diverge_row(value, max_abs, favors_positive, capped=False):
    """One row's bar geometry for the shared diverging-bar chart (the
    'bobber' — originally built only for ML's Model Factors, now shared by
    Spread and Total too via _diverge_panel below). `favors_positive` is
    the panel's OVERALL verdict (which side the full model favors); a row's
    own tone is 'pos' when it points the same direction as that verdict,
    'neg' when it fights it — that's the ✓/✗ marker, independent of the
    row's raw sign."""
    pct = (abs(value) / max_abs * 35) if max_abs else 0.0
    pct = min(pct, 35) if capped else max(pct, 4)
    row_pos = value > 0
    agree = row_pos == favors_positive
    return {
        'pct': round(pct, 2),
        'marker_pos': round(50 + pct if row_pos else 50 - pct, 2),
        'tone': 'pos' if agree else 'neg',
        'favors_pos': row_pos,
    }


def _diverge_panel(items, favors_positive, total_value, total_label, total_display,
                    total_marker_label, pos_label, neg_label, unproven=False):
    """items: [(label, value), ...] -> a full panel dict for
    _factor_diverge_panel.html, the chart every one of ML/Spread/Total's
    tabs renders through (see ml_factors_panel/spread_factors_panel/
    total_factors_panel below) — one shared chart implementation instead of
    three near-duplicate ones. `total_value`/`total_label`/`total_display`/
    `total_marker_label` describe the "Combined factors"-style summary row
    at the bottom, scaled against the SAME max_abs as the per-item rows so
    it's visually comparable to them (capped at 35% width, matching the
    original ML-only implementation this generalizes)."""
    if not items:
        return None
    max_abs = max((abs(v) for _, v in items), default=0.01) or 0.01
    rows = [{'label': label, 'value': val, **_diverge_row(val, max_abs, favors_positive)}
            for label, val in items]
    total_row = {
        'label': total_label, 'display': total_display, 'marker_label': total_marker_label,
        **_diverge_row(total_value, max_abs, favors_positive, capped=True),
    }
    return {
        'pos_label': pos_label, 'neg_label': neg_label,
        'rows': rows, 'total_row': total_row, 'unproven': unproven,
    }


def _clean_team_prefix(label, home_abbr, away_abbr):
    """MLB factor labels carry a leading team abbreviation (e.g. 'CIN SP+BP
    SIERA') since the raw contribution is signed per-team — but the panel
    header already shows both team abbrevs, so strip the redundant prefix.
    No-op for every other sport (their labels never carry one)."""
    for abbr in (home_abbr, away_abbr):
        if abbr and label.startswith(abbr + ' '):
            return label[len(abbr) + 1:]
    return label


def ml_factors_panel(game):
    """Model Factors tab — win-probability factor breakdown. Always the
    same data game cards have shown since day one; now routed through the
    shared _diverge_panel so its chart code is identical to Spread/Total's
    instead of the source of the pattern they copy."""
    model = game.get('model')
    if not model or not model.get('factors'):
        return None
    home, away = game.get('home') or {}, game.get('away') or {}
    home_abbr = home.get('abbrev') or home.get('abbr') or 'Home'
    away_abbr = away.get('abbrev') or away.get('abbr') or 'Away'
    displayed = [(l, c) for l, c in model['factors'] if c]
    if not displayed:
        return None
    items = [(_clean_team_prefix(l, home_abbr, away_abbr), c) for l, c in displayed]
    favors_positive = (model.get('home_prob') or 0) > (model.get('away_prob') or 0)
    logit = model.get('logit') or 0
    home_pct = _sigmoid_pct_filter(logit)
    total_favors_home = logit > 0
    total_pct = home_pct if total_favors_home else round(100 - home_pct, 1)
    return _diverge_panel(
        items, favors_positive,
        total_value=logit, total_label='Combined factors',
        total_display=f'{total_pct}%',
        total_marker_label=home_abbr if total_favors_home else away_abbr,
        pos_label=home_abbr, neg_label=away_abbr,
    )


def _bettable_spread_display(margin, sport):
    """Format a raw regression margin as a value a book would actually
    post — half-point increments everywhere, and clamped to the fixed
    +/-1.5 run line / puck line for MLB and NHL (confirmed against 2,312
    MLB and 860 NHL graded games: that line is never anything else there),
    matching the game-card chip's own formatting (_market_chips.html)."""
    if sport in ('MLB', 'NHL'):
        magnitude = 1.5
    else:
        magnitude = round(abs(margin) * 2) / 2.0
    return magnitude if margin >= 0 else -magnitude


def spread_factors_panel(game):
    """Spread Model tab — spread_model.py's independently-fit weighted
    factors (see that module's docstring), same home/away-signed convention
    as ML's factors so it shares the exact chart semantics."""
    model = game.get('model')
    if not model or not model.get('factors'):
        return None
    sport = game.get('sport')
    wf = spread_model.weighted_factors(sport, model['factors'])
    if not wf or not wf['rows']:
        return None
    home, away = game.get('home') or {}, game.get('away') or {}
    home_abbr = home.get('abbrev') or home.get('abbr') or 'Home'
    away_abbr = away.get('abbrev') or away.get('abbr') or 'Away'
    margin = wf['margin']
    favors_positive = margin > 0
    display_margin = _bettable_spread_display(margin, sport)
    return _diverge_panel(
        wf['rows'], favors_positive,
        total_value=margin, total_label='Projected margin',
        total_display=f"{'+' if display_margin >= 0 else ''}{display_margin}",
        total_marker_label=home_abbr if favors_positive else away_abbr,
        pos_label=home_abbr, neg_label=away_abbr,
        unproven=not spread_model.is_validated(sport),
    )


app.jinja_env.globals['ml_factors_panel'] = ml_factors_panel
app.jinja_env.globals['spread_factors_panel'] = spread_factors_panel


_BET_LINE_RE = re.compile(r'([+-]?\d+(?:\.\d+)?)\s*$')
















_SPORT_SCHEDULE_ENDPOINTS = {
    'MLB': 'mlb_schedule', 'NHL': 'nhl_schedule',
    'NFL': 'nfl_schedule', 'CFB': 'cfb_schedule',
    'NBA': 'nba_schedule', 'WNBA': 'wnba_schedule',
    'CBB': 'cbb_schedule',
}


@app.context_processor
def _inject_show_lines():
    """Header 'Lines' toggle (base.html) — hides each game card's odds
    chips (not the picks table, which is already tucked behind its own
    disclosure) for browsing without wanting to see betting lines. Read
    server-side so the very first render already has the right body class
    (no toggle-on-load flash); static/main.js flips the class instantly on
    click and persists the new value via /api/toggle-lines."""
    try:
        settings = Setting.query.first()
        return {'show_lines': True if not settings else bool(settings.show_lines)}
    except Exception:
        return {'show_lines': True}

@app.context_processor
def _inject_nav_context():
    """Exposes nav_last_sport — which sport's schedule the header sport-switcher,
    bottom-nav "Today", and "Model" destinations should point at. Backed by a
    plain (unsigned, non-sensitive) `last_sport` cookie set by each sport
    schedule route on render (see _set_last_sport_cookie), since sport is a
    filter rather than its own nav destination and other pages need to
    remember where you last were."""
    sport = (request.cookies.get('last_sport') or 'MLB').upper()
    if sport not in _SPORT_SCHEDULE_ENDPOINTS:
        sport = 'MLB'
    return {'nav_last_sport': sport}


def _set_last_sport_cookie(resp, sport):
    """1-year max_age — without an explicit expiry this would default to a
    session cookie that mobile browsers routinely clear on full app close,
    silently resetting the Today tab's destination on every cold start."""
    resp.set_cookie('last_sport', sport, max_age=60 * 60 * 24 * 365)
    return resp


_HUB_SPORTS = [
    ('MLB', '⚾', 'mlb_schedule'),
    ('NFL', '🏈', 'nfl_schedule'),
    ('CFB', '🎓', 'cfb_schedule'),
    ('NBA', '🏀', 'nba_schedule'),
    ('WNBA', '🏀', 'wnba_schedule'),
    ('CBB', '🏀', 'cbb_schedule'),
    ('NHL', '🏒', 'nhl_schedule'),
]


def _active_hub_sports():
  return [e for e in _HUB_SPORTS if in_season(e[0])]


@contextmanager
def _cache_only(*modules):
    """Makes the given API modules' _cached_get serve whatever's already
    cached, however stale, instead of ever blocking on a live fetch — see
    each module's _CACHE_ONLY. Used around the Tonight hub's per-sport
    builder calls below: the hub only needs a fast best-effort summary, not
    the live-freshness guarantee each sport's own schedule page pays for.

    Caveat: _CACHE_ONLY is a plain module-level flag, not thread-local, so
    it's briefly visible to any other concurrent call into the same module —
    acceptable here since this is a low-traffic personal app, but it would
    need to be thread-local (or the flag passed explicitly as a parameter)
    if real concurrent multi-user traffic ever became a concern."""
    for m in modules:
        m._CACHE_ONLY = True
    try:
        yield
    finally:
        for m in modules:
            m._CACHE_ONLY = False


def _hub_fetch_with_fallback(modules, fetch_fn, is_empty=None, live=False):
    """Cache-only fetch for the Today hub, with one live-fetch retry when
    the cache-only pass comes back completely empty. A cache-only read can
    turn up empty not just on a real no-games day but also on a cold cache
    — nothing's been fetched into `modules`' in-process cache yet (right
    after a restart, or before the hourly warmer's first successful tick
    of the day) — and the two look identical from here. Retrying live
    tells them apart: a genuine no-games day confirms empty again (cheap,
    one HTTP round trip) while a cold cache gets populated and the hub
    stops showing that sport as dead for the rest of its TTL window. Mirrors
    the bug fixed for NHL in nhl_api._get_schedule_raw (mismatched cache
    keys there; this is the more general case — any reason the cache-only
    key never got written).

    `is_empty` overrides the default check — needed for the week-based
    sports (NFL/CFB), whose build_week_schedule_context() always returns a
    populated metadata dict (week/season/...) even when its own 'days' list
    is empty, so plain truthiness never trips the retry. The default covers
    the day-based sports (MLB/NHL/NBA/WNBA), whose build_schedule_context()
    returns a list of day dicts that's non-empty (and so falsy-truthy) even
    when every day's own 'games' list is — a stale cache entry for a date
    that had no games yet when it was written reads as a real no-games day
    otherwise, so a game added since never gets picked up until the cache
    naturally expires.

    `live=True` skips the cache-only pass entirely and just fetches normally
    (each module's own TTLs apply). The background stale-while-revalidate
    rebuild uses it: cache-only reads ignore TTL, and only the scheduler-
    leader worker's warmer ever refreshes those caches — so on the other
    gunicorn workers the hub kept serving whatever scoreboard it first
    cached (7:30 games still 'Preview' at 9:30)."""
    if live:
        return fetch_fn()
    is_empty = is_empty or (lambda r: not r or not any(day.get('games') for day in r))
    with _cache_only(*modules):
        result = fetch_fn()
    if is_empty(result):
        result = fetch_fn()
    return result


def _schedule_matchups(schedule, sport=None):
  """Flat list of per-game summaries for every game in a schedule (list of
  {'games': [...]} day dicts) — used by the Today hub so a sport with games
  but no qualifying pick still shows its actual slate instead of just 'no
  picks'. Tolerates both abbr/abbrev key naming used across the
  sport-specific *_api.py modules (MLB uses 'abbr', everyone else
  'abbrev').

  Also carries live score/clock so the hub's unified game list can show
  real in-progress state instead of just a status label — the same fields
  each sport's own schedule-page card already renders from this same game
  dict (inning_info/bases for MLB, live_clock for NHL; NFL/CFB/NBA/WNBA
  schedule cards show only score + 'Live', so that's all we surface for
  them too — nothing invented beyond what the app already displays
  elsewhere). `game_id`/`game_pk` link straight to that sport's game-center
  page, same path each sport's own card uses."""
  out = []
  live_states = None
  for day in (schedule or []):
    for g in day.get('games', []):
      away = g.get('away') or {}
      home = g.get('home') or {}
      odds = g.get('odds') or {}
      clock = g.get('inning_info') or g.get('live_clock') or (g.get('live_state') or {}).get('clock_text') or ''
      if not clock and g.get('status') == 'Live' and sport in _LIVE_STATE_FNS:
        # NBA/WNBA/CBB schedule data has no clock; their live-score lookup
        # (2-minute cache, keyed like game_key) does.
        if live_states is None:
          try:
            live_states = _LIVE_STATE_FNS[sport]() or {}
          except Exception:
            live_states = {}
        clock = ((live_states.get(g.get('game_key')) or {}).get('live_state') or {}).get('clock_text') or ''
      venue = g.get('venue') or ''
      if isinstance(venue, dict):
        venue = venue.get('name', '')
      game_id = g.get('game_pk') if sport == 'MLB' else g.get('game_id')
      out.append({
          'matchup':       f"{away.get('abbrev') or away.get('abbr') or ''} @ {home.get('abbrev') or home.get('abbr') or ''}",
          'away_abbr':     away.get('abbrev') or away.get('abbr') or '',
          'home_abbr':     home.get('abbrev') or home.get('abbr') or '',
          'away_name':     away.get('name', ''),
          'home_name':     home.get('name', ''),
          'away_logo':     away.get('logo_url', ''),
          'home_logo':     home.get('logo_url', ''),
          'game_time_utc': g.get('game_time_utc', ''),
          'status':        g.get('status', ''),
          'away_score':    _int_score(away.get('score')),
          'home_score':    _int_score(home.get('score')),
          'live_clock':    _short_clock(clock),
          'bases':         g.get('bases'),
          'href':          (f"/{sport.lower()}/game/{game_id}" if (sport and game_id) else ''),
          'game_id':       game_id,
          # Featured-game card / Graveyard Shift board / Game Center rail
          # need the same odds, model and linescore every sport's own card
          # already renders — see _hub_linescore for the shape normalization.
          'venue':         venue,
          'game_key':      g.get('game_key', ''),
          'home_prob':     (g.get('model') or {}).get('home_prob'),
          'ml_away':       odds.get('away_best'),
          'ml_home':       odds.get('home_best'),
          'home_spread':   odds.get('home_spread'),
          'line_is_close': False,
          'linescore':     _hub_linescore(g.get('linescore')),
      })
      _fill_closing_line(out[-1], sport)
  return out


def _fill_closing_line(row, sport):
  """Live/Final games lose their odds from ESPN's feed at tip-off — fall
  back to the last pregame DraftKings snapshot odds_history recorded (key =
  game_key + the start hour, same hist_key odds_api.py writes) so the board
  shows the closing line instead of a blank."""
  if row['status'] not in ('Live', 'Final') or not row['game_key'] or not row['game_time_utc']:
    return
  if row['ml_home'] is not None or row['home_spread'] is not None:
    return
  import odds_history
  try:
    start = datetime.fromisoformat(row['game_time_utc'].replace('Z', '+00:00'))
  except ValueError:
    return
  close = odds_history.get_closing_snapshot(_SPORT_ODDS_KEY.get(sport, sport),
                                            f"{row['game_key']}_{start.strftime('%Y-%m-%dT%H')}", start)
  if close:
    row.update(ml_home=close['home_odds'], ml_away=close['away_odds'],
               home_spread=close['home_spread'], line_is_close=True)


def _int_score(v):
  """Scores arrive as ints from some sport modules and strings ("78") from
  the ESPN-backed ones — normalize so comparisons/subtraction work."""
  if v is None or v == '':
    return None
  try:
    return int(float(v))
  except (TypeError, ValueError):
    return None


def _hub_linescore(ls):
  """One linescore shape for every sport: {'periods': [{'label', 'away',
  'home'}], 'rhe': {'away': {r,h,e}, 'home': {...}} | None}. MLB's builder
  emits {'innings': [{num, away_runs, home_runs}], 'totals': ...} (padded
  here to 9 so the table doesn't grow mid-game); every other sport already
  emits the flat period list (_parse_linescores / _get_period_linescore)."""
  if not ls:
    return None
  if isinstance(ls, dict) and 'innings' in ls:
    periods = [{'label': str(i.get('num', '')),
                'away': i.get('away_runs') if i.get('away_runs') != '' else None,
                'home': i.get('home_runs') if i.get('home_runs') != '' else None}
               for i in ls['innings']]
    while len(periods) < 9:
      periods.append({'label': str(len(periods) + 1), 'away': None, 'home': None})
    return {'periods': periods, 'rhe': ls.get('totals')}
  if isinstance(ls, list):
    return {'periods': ls, 'rhe': None}
  return None








_LIVE_STATE_FNS = {'NBA': nba_api.get_live_game_states, 'WNBA': wnba_api.get_live_game_states,
                   'CBB': cbb_api.get_live_game_states}
_CLOCK_UNIT = {'quarter': 'Q', 'period': 'P', 'half': 'H'}


def _short_clock(text):
  """ESPN's '5:21 - 2nd Quarter' / '12:34 - 1st Half' / 'End of 1st Quarter'
  -> 'Q2 · 5:21' / '1H · 12:34' / 'End Q1', to match hockey's 'P1 · 19:35'.
  Anything it doesn't recognize (MLB innings, 'Halftime') passes through."""
  t = (text or '').strip()
  if not t:
    return ''
  if t.lower() in ('halftime', 'half'):
    return 'Half'
  m = re.match(r'^(?:(\d+:\d+(?:\.\d)?)\s*-\s*)?(end of\s+)?(\d)(?:st|nd|rd|th)(?:\s+(quarter|half|period))?$', t, re.I)
  if m:
    clock, end, n, unit = m.group(1), m.group(2), m.group(3), (m.group(4) or 'quarter').lower()
    label = f'{n}H' if unit == 'half' else f'{_CLOCK_UNIT[unit]}{n}'
    if end:
      return f'End {label}'
    return f'{label} · {clock}' if clock else label
  m = re.match(r'^(?:(\d+:\d+(?:\.\d)?)\s*-\s*)?(end of\s+)?(\d*)\s*OT$', t, re.I)
  if m:
    clock, end, n = m.group(1), m.group(2), m.group(3)
    label = f'{n}OT' if n and n != '1' else 'OT'
    return f'End {label}' if end else (f'{label} · {clock}' if clock else label)
  return t


def _hub_sport_data(sport, icon, href, today_str, live=False):
  """One sport's slice of the Today hub: fetch its schedule, run the same
  prep each sport's own page runs, and rank its recommendations. Runs
  inside a worker thread (see index() below), so DB access is wrapped in
  its own app context — Flask-SQLAlchemy's session is scoped per context,
  not shared with the request thread that spawned this one. `href` is
  resolved by the caller (url_for needs a request context, which a worker
  thread doesn't have — only the app context this function pushes itself).
  Never raises: a single sport's fetch failing (network hiccup, etc.)
  degrades to an empty card instead of taking the whole hub down."""
  try:
    with app.app_context():
      games_today = 0
      top_picks = []
      all_games = []

      if sport == 'MLB':
        schedule = _hub_fetch_with_fallback(
            [mlb_api], lambda: mlb_api.build_schedule_context(target_date=today_str), live=live)
        # No _upsert_predictions here — this is a read-only display, and
        # writing from 6 threads at once against one SQLite file serializes
        # (and can stall) on the DB's write lock. /mlb's own page, and the
        # 2-hourly cache warmer, are the ones responsible for persisting
        # this; the hub only needs to read what's already there.
        _attach_graded_results(schedule, 'MLB')
        games_today = sum(len(day.get('games', [])) for day in (schedule or []))
        all_games = _schedule_matchups(schedule, sport='MLB')
        all_candidates = _mlb_candidates(schedule)
        best_bets = _mlb_best_bets(schedule, all_candidates)
        ranked = sorted(best_bets or all_candidates[:5], key=lambda b: -b['adj_edge'])
        for b in ranked[:5]:
          top_picks.append({
              'sport':         'MLB', 'icon': icon, 'href': href,
              'matchup':       f"{b['away_abbr']} @ {b['home_abbr']}",
              'pick_label':    b['pick_abbr'],
              'market':        'ml',
              'edge':          b['adj_edge'],
              'ev_pct':        b['ev_pct'],
              'amer_odds':     b['amer_odds'],
              # Normalized to the shared edge-pos/edge-neutral palette (the
              # other sports' _edge_recommendations already use it) rather
              # than MLB schedule page's own kelly-strong/value/lean classes,
              # which are scoped to mlb_schedule.html's own <style> block.
              'k_label':       b['k_label'],
              'k_cls':         'edge-pos' if b['adj_edge'] > 0 else 'edge-neutral',
              'game_time_utc': b['game_time_utc'],
              'pips':          _confidence_pips('MLB', 'ml', b['adj_prob'] / 100.0),
              'omen_score':    b['omen_score'],
              'score_kind':    b['score_kind'],
              'logo_url':      b['pick_logo'],
              'live':          b['live'],
              'outcome':       {'W': True, 'L': False}.get(b['outcome']),
          })
      else:
        if sport == 'NHL':
          day_nav = _build_day_nav(0)
          schedule = _hub_fetch_with_fallback(
              [nhl_api, injuries_api], lambda: nhl_api.build_schedule_context(target_date=day_nav['date']), live=live)
        elif sport == 'NBA':
          day_nav = _build_day_nav(0)
          schedule = _hub_fetch_with_fallback(
              [nba_api], lambda: nba_api.build_schedule_context(target_date=day_nav['date']), live=live)
        elif sport == 'WNBA':
          day_nav = _build_day_nav(0)
          schedule = _hub_fetch_with_fallback(
              [wnba_api], lambda: wnba_api.build_schedule_context(target_date=day_nav['date']), live=live)
        elif sport == 'CBB':
          day_nav = _build_day_nav(0)
          schedule = _hub_fetch_with_fallback(
              [cbb_api], lambda: cbb_api.build_schedule_context(target_date=day_nav['date']), live=live)
        elif sport == 'NFL':
          week_ctx = _hub_fetch_with_fallback([nfl_api], nfl_api.build_week_schedule_context,
                                               is_empty=lambda r: not r.get('days'), live=live)
          schedule = [d for d in week_ctx['days'] if d.get('date') == today_str]
        else:  # CFB
          week_ctx = _hub_fetch_with_fallback([cfb_api], cfb_api.build_week_schedule_context,
                                               is_empty=lambda r: not r.get('days'), live=live)
          schedule = [d for d in week_ctx['days'] if d.get('date') == today_str]

        # See the MLB branch above re: no _upsert_predictions here.
        _stamp_confidence_blend(schedule, sport)
        _stamp_movement(schedule, sport)
        _stamp_dow(schedule, sport)
        _attach_graded_results(schedule, sport)
        games_today = sum(len(day.get('games', [])) for day in (schedule or []))
        if sport == 'CBB':
          # 50-180 college games a night would swamp the hub's unified list;
          # keep the ones with a market line or a Top-25 team. The count
          # above still reports the full slate, and /cbb has every game.
          schedule = [{**day, 'games': [g for g in day.get('games', [])
                                        if g.get('odds') or g['home'].get('rank_display')
                                        or g['away'].get('rank_display')]}
                      for day in (schedule or [])]
        all_games = _schedule_matchups(schedule, sport=sport)
        recommended = _edge_recommendations(schedule, sport, limit=5)
        for r in recommended:
          g = r['game']
          top_picks.append({
              'sport':         sport, 'icon': icon, 'href': href,
              'matchup':       f"{g['away'].get('abbrev') or g['away'].get('abbr')} @ {g['home'].get('abbrev') or g['home'].get('abbr')}",
              'pick_label':    r['pick_label'],
              'market':        r['market'],
              'edge':          r['edge'],
              'ev_pct':        r['ev_pct'],
              'amer_odds':     r['amer_odds'],
              'k_label':       r['k_label'],
              'k_cls':         r['k_cls'],
              'game_time_utc': g.get('game_time_utc', ''),
              'pips':          r['pips'],
              'omen_score':    r['omen_score'],
              'score_kind':    r['score_kind'],
              'logo_url':      (g['away'] if r['pick_side'] == 'away' else g['home']).get('logo_url', ''),
              'live':          r['live'],
              'outcome':       r['outcome'],
          })
  except Exception:
    games_today, top_picks, all_games = 0, [], []

  summary = {'sport': sport, 'icon': icon, 'href': href,
             'games_today': games_today, 'top_picks': top_picks[:3],
             'all_games': all_games}
  return summary, top_picks


_hub_cache = {'ts': 0.0, 'data': None}
_HUB_CACHE_TTL = 60  # seconds — long enough to absorb refreshes/back-and-forth
                     # navigation, short enough that a game going live still
                     # shows up within a minute. Caches only the computed
                     # sport data, never the rendered page.
_hub_refresh_lock = threading.Lock()
_hub_refreshing = False  # guarded by _hub_refresh_lock — collapses concurrent
                         # stale-cache hits into a single background rebuild
                         # instead of one per request.
_HUB_SLICE_MAX_AGE = 15 * 60  # how old another worker's slice can be and still
                              # stand in for a cold rebuild (see _hub_from_slices)


def _rebuild_hub_cache(live=False):
  """Does the actual 6-sport fan-out and stores the result in _hub_cache.
  Runs either inline (nothing cached yet — a request has to wait on
  *something*) or on a background thread (stale-while-revalidate path in
  _ensure_hub_cache() below, with live=True — see _hub_fetch_with_fallback).
  Always clears _hub_refreshing, even on failure — otherwise one exception
  would freeze this worker's hub until the next restart."""
  global _hub_refreshing
  try:
    _do_rebuild_hub_cache(live)
  finally:
    with _hub_refresh_lock:
      _hub_refreshing = False


def _do_rebuild_hub_cache(live):
  today = datetime.now(_ET).date()
  today_str = today.strftime('%Y-%m-%d')

  # url_for needs a request context, which the background-refresh thread
  # (stale-while-revalidate path in index() below) never has — these are
  # fixed routes with no args, so resolving them inside a throwaway
  # test_request_context works the same as doing it from a real request.
  with app.test_request_context():
    hrefs = {sport: url_for(endpoint) for sport, icon, endpoint in _active_hub_sports()}

  with ThreadPoolExecutor(max_workers=max(1, len(_active_hub_sports()))) as pool:
    futures = [pool.submit(_hub_sport_data, sport, icon, hrefs[sport], today_str, live)
               for sport, icon, endpoint in _active_hub_sports()]
    results = [f.result() for f in futures]

  for summary, picks in results:
    _put_hub_slice(summary['sport'], today_str, summary, picks)
  _assemble_hub(results, today, time.time())


def _put_hub_slice(sport, today_str, summary, picks):
  loader_state.put_slice(f'hub-{sport}', {'day': today_str, 'summary': summary, 'picks': picks})


def _hub_from_slices(skip=()):
  """Assemble this worker's hub from slices any worker wrote (see
  loader_state) instead of rebuilding it. Sports in `skip` come in as empty
  cards — the loader's "Open without <sport>". Returns False, leaving the
  cache cold, while any other sport is missing or older than
  _HUB_SLICE_MAX_AGE. The cache's ts is the oldest slice's, so a stale
  assembly triggers the normal background live refresh on the next visit."""
  today = datetime.now(_ET).date()
  today_str = today.strftime('%Y-%m-%d')
  results, oldest = [], time.time()
  for sport, icon, endpoint in _active_hub_sports():
    hit = loader_state.get_slice(f'hub-{sport}', _HUB_SLICE_MAX_AGE)
    if hit and hit[1]['day'] == today_str and sport not in skip:
      oldest = min(oldest, hit[0])
      results.append((hit[1]['summary'], hit[1]['picks']))
    elif sport in skip:
      with app.test_request_context():
        href = url_for(endpoint)
      results.append(({'sport': sport, 'icon': icon, 'href': href, 'games_today': 0,
                       'top_picks': [], 'all_games': []}, []))
    else:
      return False
  _assemble_hub(results, today, oldest - _HUB_CACHE_TTL if skip else oldest)
  return True


def _assemble_hub(results, today, ts):
  sport_summaries = [summary for summary, _picks in results]
  unified_picks = [p for _summary, picks in results for p in picks]
  unified_picks = [p for p in unified_picks if p['edge'] > 0]
  unified_picks.sort(key=lambda p: -(p['omen_score'] if p['omen_score'] is not None else -1))
  unified_picks = unified_picks[:12]

  # Cross-sport live scoreboard for the hub — every in-progress game across
  # all 6 sports, newest/edge-flagged first, so "live stats on the home
  # page" isn't scoped to whichever sport happens to have a pick tonight.
  _edge_by_matchup = {p['matchup']: p for p in unified_picks}
  all_games_today = []
  for summary in sport_summaries:
    for g in summary['all_games']:
      pick = _edge_by_matchup.get(g['matchup'])
      all_games_today.append({**g, 'sport': summary['sport'], 'icon': summary['icon'],
                              'edge_pick': pick})
  # Grouped by sport (football first), then live → upcoming → final, then
  # start time within each group.
  _status_rank = {'Live': 0, 'Preview': 1, 'Final': 2}
  _sport_rank = {s: i for i, s in enumerate(('NFL', 'CFB', 'NBA', 'NHL', 'CBB', 'MLB', 'WNBA'))}
  all_games_today.sort(key=lambda g: (
      _sport_rank.get(g['sport'], 99),
      _status_rank.get(g['status'], 1),
      g['game_time_utc'] or ''))
  live_games_today = [g for g in all_games_today if g['status'] == 'Live']

  today_display = _fmt(today, '%A, %B %-d')

  _hub_cache['data'] = (sport_summaries, unified_picks, today_display, all_games_today, live_games_today)
  _hub_cache['ts'] = ts


@app.route('/')
@app.route('/bets', endpoint='bets_page')
def index():
  """Today — a cross-sport hub. Pulls each sport's own recommendation list
  (MLB's omen-score _mlb_candidates/_mlb_best_bets, everyone else's shared
  _edge_recommendations) scoped to just today's games, merges them into one
  edge-ranked list, and shows a per-sport summary card linking to that
  sport's full schedule page for the detailed view. Read-only display: it
  doesn't persist daily_rank/game_key stamping the way visiting a sport's
  own page does — those still happen only on /mlb, /nfl, etc.

  The 6 sports' fetches are independent network+DB work, so they run in
  parallel via a thread pool rather than one after another — sequentially
  this page was paying the full cold-cache cost of every sport, one at a
  time, on every visit (schedule data's TTL is only 2 min, well under the
  cache-warmer's 2-hour cadence).

  Stale-while-revalidate: once there's anything cached at all, a request
  past _HUB_CACHE_TTL still gets served that stale copy immediately — a
  background thread refreshes it for next time instead of making the
  request itself pay the full per-sport rebuild cost (measured up to ~17s
  cold, dwarfing the TTL). A cold worker first tries the slices other
  workers already built (_hub_from_slices); failing that it serves the
  loader, which builds each sport with its own request (/api/hub/sport/…)
  and comes back here once they're in."""
  if _hub_cache['data'] is None:
    skip = tuple(s for s in (request.args.get('without') or '').upper().split(',') if s)
    if not _hub_from_slices(skip):
      return _hub_loader_page()
  sport_summaries, unified_picks, today_display, all_games_today, live_games_today = _ensure_hub_cache()
  games = all_games_today
  live_games_today = [g for g in games if g['status'] == 'Live']

  # Featured game: a live game the model likes, else any live game — falls
  # back to the Lock of the Night card in the template when nothing's in
  # progress.
  featured = (next((g for g in live_games_today if g['edge_pick']), None)
              or (live_games_today[0] if live_games_today else None))
  if featured and featured.get('game_id'):
    import game_feed
    live_wp = game_feed.get_live_winprob(featured['sport'], featured['game_id'])
    if live_wp is not None:
      featured = {**featured, 'live_home_prob': live_wp}

  sport_counts = {}
  for g in games:
    sport_counts[g['sport']] = sport_counts.get(g['sport'], 0) + 1

  return render_template(_HUB_TEMPLATE.get(request.endpoint, 'today.html'), today_display=today_display,
                         sport_summaries=sport_summaries, top_picks=unified_picks,
                         all_games_today=games, live_games_today=live_games_today,
                         featured=featured, sport_counts=sport_counts)


# Today shows your teams and scores; Bets shows the same day's picks, lines
# and model edges. Same cached hub data, two templates.
_HUB_TEMPLATE = {'index': 'today.html', 'bets_page': 'bets.html'}


def _ensure_hub_cache():
  global _hub_refreshing
  now = time.time()
  if _hub_cache['data'] is None:
    if not _hub_from_slices():
      _rebuild_hub_cache()
  elif (now - _hub_cache['ts']) >= _HUB_CACHE_TTL:
    with _hub_refresh_lock:
      already_refreshing = _hub_refreshing
      _hub_refreshing = True
    if not already_refreshing:
      threading.Thread(target=loader_state.job('Today hub refresh')(_rebuild_hub_cache), kwargs={'live': True},
                       daemon=True, name='hub-refresh').start()
  return _hub_cache['data']


def _hub_loader_page():
  """Cold-start page for Today: the shared loader with one row per sport,
  each fetched from /api/hub/sport/<sport>. Marked so the service worker
  never keeps it as the page's "last saved" copy."""
  sources = [{'key': sport, 'label': f'{icon} {sport}', 'detail': 'Scores, odds and the model',
              'url': url_for('api_hub_sport', sport=sport)}
             for sport, icon, _endpoint in _active_hub_sports()]
  resp = make_response(render_template('hub_loading.html', sources=sources))
  resp.headers['Cache-Control'] = 'no-store'
  resp.headers['X-DM-Loader'] = '1'
  return resp


@app.route('/api/hub/sport/<sport>')
def api_hub_sport(sport):
  """Build one sport's slice of the Today hub and share it with every
  worker (loader_state). The cold-start loader calls this once per sport,
  so each séance row is its own real request with its own timing."""
  entry = next((e for e in _HUB_SPORTS if e[0] == sport.upper()), None)
  if entry is None:
    abort(404)
  sport, icon, endpoint = entry
  today_str = datetime.now(_ET).date().strftime('%Y-%m-%d')
  summary, picks = _hub_sport_data(sport, icon, url_for(endpoint), today_str)
  _put_hub_slice(sport, today_str, summary, picks)
  return jsonify({'sport': sport, 'games': summary['games_today'], 'picks': len(picks)})


@app.route('/api/loader/jobs')
def api_loader_jobs():
  """Background jobs running right now in any worker — the loader's "The
  crypt is busy" state names these."""
  now = time.time()
  return jsonify({'jobs': [{'label': j['label'], 'running_s': int(now - j['started'])}
                           for j in loader_state.running_jobs()]})


@app.route('/stats')
def stats_page():
  """The Almanac — full-league standings for one sport at a time
  (?sport=NHL), from standings_api.get_standings: every team's W-L,
  differential, home/away, Last 10 + streak and a newest-first Last 5 that
  comes from one consistent source per sport (see that module's
  docstring). Tonight's teams are highlighted using whatever the hub cache
  already holds — never forces a 6-sport rebuild just to shade rows.

  Also: league-wide trend cards, a Face-off comparison (any two teams in
  the sport, client-side from the same rows) and the user's settled-bet
  ledger for that sport."""
  import standings_api
  cached = _hub_cache['data']
  all_games_today = cached[3] if cached else []
  today_display = cached[2] if cached else _fmt(datetime.now(_ET).date(), '%A, %B %-d')

  default_sport = next((g['sport'] for g in all_games_today), 'NFL')
  sport = (request.args.get('sport') or default_sport).upper()
  if sport not in standings_api.SPORTS:
    sport = default_sport
  data = standings_api.get_standings(sport) or {'season': None, 'rows': [], 'groups': []}
  rows = data['rows']

  tonight = {}
  for g in all_games_today:
    if g['sport'] == sport:
      tonight[g['away_abbr']] = g
      tonight[g['home_abbr']] = g
  for r in rows:
    g = tonight.get(r['abbr'])
    r['tonight'] = {'matchup': g['matchup'], 'href': g['href']} if g else None
    r['diff_pg'] = round(r['diff'] / r['gp'], 2) if (r['diff'] is not None and r['gp']) else None

  # Trend cards: hottest/coldest current streak, best Last 10, best
  # per-game differential — league-wide, from the same rows.
  def _streak_n(r, kind):
    s = r['streak'] or ''
    return int(s[1:]) if s[:1] == kind and s[1:].isdigit() else 0
  trends = []
  played = [r for r in rows if r['gp']]
  if played:
    hot = max(played, key=lambda r: _streak_n(r, 'W'))
    if _streak_n(hot, 'W') >= 2:
      trends.append({'tag': 'Hot', 'cls': 'hot', 'team': hot, 'big': hot['streak'], 'unit': 'streak'})
    cold = max(played, key=lambda r: _streak_n(r, 'L'))
    if _streak_n(cold, 'L') >= 2:
      trends.append({'tag': 'Cold', 'cls': 'cold', 'team': cold, 'big': cold['streak'], 'unit': 'streak'})
    l10 = [r for r in played if r['form']]
    if l10:
      best = max(l10, key=lambda r: (sum(1 for x in r['form'] if x == 'W') / len(r['form']), len(r['form'])))
      trends.append({'tag': 'Form', 'cls': 'best', 'team': best, 'big': best['l10'],
                     'unit': f"last {len(best['form'])}"})
    with_diff = [r for r in played if r['diff_pg'] is not None]
    if with_diff:
      top = max(with_diff, key=lambda r: r['diff_pg'])
      trends.append({'tag': 'Margin', 'cls': 'margin', 'team': top,
                     'big': f"{'+' if top['diff_pg'] > 0 else ''}{top['diff_pg']:g}", 'unit': 'diff / game'})

  # Face-off defaults: tonight's first matchup in this sport, else #1 vs #2.
  first = next((g for g in all_games_today if g['sport'] == sport), None)
  faceoff = ((first['away_abbr'], first['home_abbr']) if first
             else tuple(r['abbr'] for r in rows[:2]) if len(rows) >= 2 else (None, None))

  ledger = _paper_record(sport)

  # NFL: the division races, each team with ESPN FPI's season-simulation odds.
  divisions = []
  if sport == 'NFL':
    proj = standings_api.nfl_projections()
    for r in rows:
      r['proj'] = proj.get(r['abbr'])
    for g in data['groups']:
      divisions.append((g, sorted((r for r in rows if r['group'] == g), key=lambda r: r.get('group_order', 99))))
  return render_template('stats.html', today_display=today_display, sport=sport, divisions=divisions,
                         sports=standings_api.SPORTS, season=data['season'], rows=rows,
                         groups=data['groups'], trends=trends, faceoff=faceoff, ledger=ledger,
                         subnav_sport=sport, ouija_targets=_cached_ouija_target_count() if sport == 'NFL' else None)


def _cached_ouija_target_count():
  """TARGET count from an already-built default Ouija Board, else None —
  the Stats page link must never pay for a cold board build."""
  hit = _matchup_board_cache.get('')
  if hit and time.time() - hit[0] < _MATCHUP_BOARD_TTL:
    return len(hit[1]['targets'])
  return None




@app.template_global()
def game_center_extras(game):
  """Hero linescore + per-game Whispers for game_detail.html,
  which six different routes render — a template global keeps this in one
  place instead of threading three new kwargs through every one of them.
  Whispers come from whatever the hub cache already holds (never triggers
  a 6-sport rebuild just to draw a rail card); empty when it's cold."""
  if not game:
    return {'linescore': None, 'whispers': []}
  key = game.get('game_key', '')
  whispers = []
  cached = _hub_cache['data']
  if cached and key:
    _s, unified_picks, _d, all_games_today, _l = cached
    whispers = [w for w in _build_whispers(all_games_today, unified_picks, limit=200)
                if w.get('game_key') == key][:6]
  return {'linescore': _hub_linescore(game.get('linescore')), 'whispers': whispers}


_WHISPER_COLORS = {'LIVE': 'live', 'LINE': 'line', 'INJURY': 'injury', 'FINAL': 'final',
                   'MODEL': 'model', 'NEWS': 'news'}
_WHISPER_LABELS = {'LIVE': 'Live action', 'LINE': 'Line moves', 'INJURY': 'Injuries',
                   'FINAL': 'Finals', 'MODEL': 'Model', 'NEWS': 'News'}


def _whisper_group(ts_et, now_et):
  if (now_et - ts_et).total_seconds() <= 30 * 60:
    return 'Right now'
  if ts_et.hour >= 17:
    return 'Earlier tonight'
  if ts_et.hour >= 12:
    return 'This afternoon'
  return 'This morning'


def _build_whispers(games, unified_picks, limit=40):
  """Cross-sport feed of what moved today — the real, already-ingested
  signals this codebase has, merged and sorted newest first. Nothing here
  is fabricated: a quiet day for a given signal just contributes nothing.

  Sources: live/final scores + model edge flags (free — already in the hub
  cache), odds moves (odds_history.recent_moves — a real changes-only log),
  news (NewsSentiment) and injury-status changes (InjuryStatus.updated_at,
  the closest thing to a change timestamp that table has — see its
  docstring above; "from" status is the player's most recent prior-day
  row, when one exists).

  Items share one dict shape; the optional `line`/`final`/`injury` sub-dicts drive the detail boxes."""
  today_str = datetime.now(_ET).strftime('%Y-%m-%d')
  now_utc = datetime.now(timezone.utc)
  games_by_key = {g['game_key']: g for g in games if g.get('game_key')}
  games_by_matchup = {g['matchup']: g for g in games}
  items = []

  def _item(ts, type_, sport, g=None, text='', **extra):
    # game/href kwargs are only the fallback for items with no hub game.
    game, href = extra.pop('game', ''), extra.pop('href', '')
    items.append({'ts': ts, 'type': type_, 'sport': sport,
                  'game': g['matchup'] if g else game,
                  'href': (g['href'] or href) if g else href,
                  'game_key': g['game_key'] if g else '',
                  'text': text, **extra})

  for g in games:
    if g['away_score'] is None or g['home_score'] is None:
      continue
    if g['status'] == 'Live':
      text = f"{g['away_abbr']} {g['away_score']}, {g['home_abbr']} {g['home_score']}"
      _item(now_utc, 'LIVE', g['sport'], g, text + (f" — {g['live_clock']}." if g['live_clock'] else '.'))
    elif g['status'] == 'Final':
      try:
        ts = datetime.fromisoformat(g['game_time_utc'].replace('Z', '+00:00')) if g['game_time_utc'] else now_utc
      except ValueError:
        ts = now_utc
      a_won = g['away_score'] > g['home_score']
      w_abbr, w_sc, l_abbr, l_sc = ((g['away_abbr'], g['away_score'], g['home_abbr'], g['home_score']) if a_won
                                    else (g['home_abbr'], g['home_score'], g['away_abbr'], g['away_score']))
      _item(ts, 'FINAL', g['sport'], g, f"{w_abbr} beat {l_abbr}.",
            final={'winner': f"{w_abbr} {w_sc}", 'loser': f"{l_abbr} {l_sc}"})

  for p in unified_picks[:8]:
    # MLB's pick_label is a bare team abbr ("MIL") so the market needs
    # spelling out; everyone else's already says it ("TOR ML", "SEA +1.5"),
    # so appending "(ml)" again would just be noise.
    mkt_suffix = '' if p['market'].lower() in p['pick_label'].lower() else f" ({p['market']})"
    _item(now_utc, 'MODEL', p['sport'], games_by_matchup.get(p['matchup']),
          f"Model flags {p['pick_label']}{mkt_suffix} at "
          f"{'+' if p['edge'] > 0 else ''}{p['edge']}% edge — {p['k_label']}.",
          game=p['matchup'], href=p['href'])

  import odds_history as _oh
  _odds_key_to_sport = {v: k for k, v in _SPORT_ODDS_KEY.items()}
  _fmt_ml = lambda v: '—' if v is None else (f"+{v}" if v > 0 else str(v))
  for m in _oh.recent_moves(limit=20):
    try:
      ts = datetime.fromisoformat(m['recorded_at'])
    except ValueError:
      continue
    sport = _odds_key_to_sport.get(m['sport'], m['sport'])
    # game_key is "home team_away team_YYYY-MM-DDTHH" (odds_api.py's
    # hist_key) — the same normalized home_away prefix the schedule
    # builders stamp on each game, so it resolves straight to the hub game.
    key = _ODDS_GAME_KEY_HOUR_RE.sub('', m['game_key'])
    g = games_by_key.get(key)
    if g:
      h_abbr, a_abbr = g['home_abbr'], g['away_abbr']
    else:
      _home, _, _away = key.partition('_')
      h_abbr, a_abbr = _home.title(), _away.title()
    label = f"{a_abbr} @ {h_abbr}"
    if m['home_spread'] != m['prev_home_spread'] and m['home_spread'] is not None:
      line = {'market': f"{h_abbr} spread", 'from': m['prev_home_spread'], 'to': m['home_spread']}
      text = f"DraftKings moved the {h_abbr} spread."
    elif m['total_line'] != m['prev_total_line'] and m['total_line'] is not None:
      line = {'market': 'Total', 'from': m['prev_total_line'], 'to': m['total_line']}
      text = "DraftKings moved the total."
    elif m['home_odds'] == m['prev_home_odds'] and m['away_odds'] == m['prev_away_odds']:
      continue  # only a spread/total price changed — nothing shown would differ
    else:
      moved_home = m['home_odds'] != m['prev_home_odds']
      abbr = h_abbr if moved_home else a_abbr
      line = {'market': f"{abbr} ML",
              'from': _fmt_ml(m['prev_home_odds'] if moved_home else m['prev_away_odds']),
              'to': _fmt_ml(m['home_odds'] if moved_home else m['away_odds'])}
      text = f"DraftKings moved the {abbr} moneyline."
    _item(ts, 'LINE', sport, g, text, line=line, game=label)

  news = (NewsSentiment.query.filter(NewsSentiment.date == today_str)
          .order_by(NewsSentiment.published_at.desc(), NewsSentiment.created_at.desc()).limit(15).all())
  for n in news:
    ts = n.published_at or n.created_at
    if ts and ts.tzinfo is None:
      ts = ts.replace(tzinfo=timezone.utc)
    _item(ts or now_utc, 'NEWS', n.sport, None,
          f"{n.player_name + ': ' if n.player_name else ''}{n.headline}", source=n.source, url=n.url)

  injuries = (InjuryStatus.query.filter(InjuryStatus.date == today_str)
              .order_by(InjuryStatus.updated_at.desc()).limit(15).all())
  prior = {}
  if injuries:
    for row in (InjuryStatus.query
                .filter(InjuryStatus.date < today_str,
                        InjuryStatus.player_id.in_([i.player_id for i in injuries]))
                .order_by(InjuryStatus.date.asc()).all()):
      prior[(row.sport, row.player_id)] = row.status  # asc order → last write is most recent
  for inj in injuries:
    ts = inj.updated_at
    if ts and ts.tzinfo is None:
      ts = ts.replace(tzinfo=timezone.utc)
    was = prior.get((inj.sport, inj.player_id))
    changed = was and was != inj.status
    # Name and status live in the detail box (whispers.html); the sentence
    # just says what kind of update it was, so neither repeats.
    _item(ts or now_utc, 'INJURY', inj.sport, None,
          f"{inj.position + ' ' if inj.position else ''}"
          + ("status changed on today's report." if changed else "on today's injury report."),
          injury={'player': inj.player_name, 'from': was if changed else None, 'to': inj.status})

  items.sort(key=lambda x: x['ts'], reverse=True)
  now_et = now_utc.astimezone(_ET)
  for w in items:
    ts_et = w['ts'].astimezone(_ET)
    w['time'] = ts_et.strftime('%-I:%M')
    w['group'] = _whisper_group(ts_et, now_et)
    w['color'] = _WHISPER_COLORS[w['type']]
  return items[:limit]


_search_cache = {'ts': 0.0, 'teams': [], 'players': []}
_SEARCH_TTL = 30 * 60


def _search_index():
  """Teams (all 6 sports, from standings_api — fetched in parallel, each
  cached 30 min there), NFL players (the only sport with a player page —
  /nfl/players?player=<id> opens their card) and tonight's games (hub
  cache, read fresh each call since it changes minute to minute)."""
  import standings_api
  now = time.time()
  # A sport whose standings feed failed shortens the cache to a minute so
  # one transient outage doesn't drop that league from search for 30.
  ttl = _SEARCH_TTL if _search_cache.get('complete') else 60
  if now - _search_cache['ts'] >= ttl or not _search_cache['teams']:
    with ThreadPoolExecutor(max_workers=len(standings_api.SPORTS)) as pool:
      boards = dict(zip(standings_api.SPORTS, pool.map(standings_api.get_standings, standings_api.SPORTS)))
    teams = []
    for sport, data in boards.items():
      for r in (data or {}).get('rows', []):
        teams.append({'kind': 'Team', 'sport': sport, 'label': r['name'] or r['abbr'], 'abbr': r['abbr'],
                      'sub': f"{sport} · {r['w']}–{r['l']}{('–' + str(r['otl'])) if r['otl'] is not None else ''} · {r['group']}",
                      'logo': r['logo'], 'href': url_for('stats_page', sport=sport) + f"#team-{r['abbr']}"})
    players = []
    try:
      rows = (db.session.query(PlayerGameStat.player_id, PlayerGameStat.player_name,
                               db.func.max(PlayerGameStat.position), db.func.max(PlayerGameStat.game_date))
              .filter(PlayerGameStat.sport == 'NFL', PlayerGameStat.player_name != '')
              .group_by(PlayerGameStat.player_id).all())
      cutoff = (datetime.now(_ET) - timedelta(days=400)).strftime('%Y-%m-%d')
      for pid, name, pos, last in rows:
        # position is often blank in this table for NFL; the 'Team' rows
        # are team-total placeholders, not players.
        if last and last >= cutoff and name != 'Team':
          players.append({'kind': 'Player', 'sport': 'NFL', 'label': name, 'abbr': '',
                          'sub': f"NFL{' · ' + pos if pos else ''} player", 'logo': '',
                          'href': url_for('nfl_players') + f"?player={pid}"})
    except Exception:
      pass
    _search_cache.update(ts=now, teams=teams, players=players,
                         complete=all(boards.get(sp) for sp in standings_api.SPORTS))
  games = []
  cached = _hub_cache['data']
  for g in (cached[3] if cached else []):
    if not g.get('href'):
      continue
    games.append({'kind': 'Game', 'sport': g['sport'], 'label': f"{g['away_name'] or g['away_abbr']} @ {g['home_name'] or g['home_abbr']}",
                  'abbr': g['matchup'], 'sub': f"{g['sport']} · {g['status'] if g['status'] != 'Preview' else 'Tonight'}",
                  'logo': g['home_logo'], 'href': g['href'],
                  'extra': f"{g['away_abbr']} {g['home_abbr']}"})
  return games + _search_cache['teams'] + _search_cache['players']


def _search(q, limit=12):
  """Ranked matches: exact abbr > label prefix > word prefix > substring;
  games outrank teams outrank players at equal strength."""
  q = (q or '').strip().lower()
  if len(q) < 2:
    return []
  kind_rank = {'Game': 0, 'Team': 1, 'Player': 2}
  scored = []
  for e in _search_index():
    label = e['label'].lower()
    abbr = e['abbr'].lower()
    hay = f"{label} {abbr} {e.get('extra', '').lower()} {e['sport'].lower()}"
    if q == abbr:
      s = 0
    elif label.startswith(q):
      s = 1
    elif any(w.startswith(q) for w in hay.split()):
      s = 2
    elif q in hay:
      s = 3
    else:
      continue
    scored.append((s, kind_rank[e['kind']], e['label'], e))
  scored.sort(key=lambda x: x[:3])
  return [e for *_k, e in scored[:limit]]


@app.route('/api/search')
def api_search():
  return jsonify([{k: e[k] for k in ('kind', 'sport', 'label', 'sub', 'logo', 'href')}
                  for e in _search(request.args.get('q'), limit=10)])


@app.route('/search')
def search_page():
  q = (request.args.get('q') or '').strip()
  results = _search(q, limit=60)
  groups = []
  for kind in ('Game', 'Team', 'Player'):
    items = [e for e in results if e['kind'] == kind]
    if items:
      groups.append({'kind': kind, 'items': items})
  return render_template('search.html', q=q, groups=groups, total=len(results))


_whispers_latest_cache = {'ts': 0.0, 'data': None}


@app.route('/api/whispers/latest')
def api_whispers_latest():
  """Newest whisper's timestamp, for the header bell's unread dot (the
  browser compares it with when it last opened /whispers). Reads the hub
  cache only if it's already warm — the bell must never be what forces a
  six-sport rebuild — and memoizes the answer for a minute."""
  now = time.time()
  if _whispers_latest_cache['data'] is not None and now - _whispers_latest_cache['ts'] < 60:
    return jsonify(_whispers_latest_cache['data'])
  data = {'latest': None, 'count': 0}
  if _hub_cache['data'] is not None:
    try:
      _summaries, unified_picks, _td, all_games_today, _live = _hub_cache['data']
      items = _build_whispers(all_games_today, unified_picks)
      # LIVE and MODEL items are stamped "now" on every build, so they'd
      # keep the dot lit forever — only types carrying a real event time count.
      stamps = [w['ts'] for w in items if w.get('ts') and w['type'] in ('LINE', 'NEWS', 'INJURY', 'FINAL')]
      if stamps:
        latest = max(stamps)
        if latest.tzinfo is None:
          latest = latest.replace(tzinfo=timezone.utc)
        data = {'latest': latest.isoformat(), 'count': len(items)}
    except Exception:
      app.logger.exception('whispers latest failed')
  _whispers_latest_cache.update(ts=now, data=data)
  return jsonify(data)


@app.route('/whispers')
def whispers_page():
  _summaries, unified_picks, today_display, all_games_today, _live = _ensure_hub_cache()
  items = _build_whispers(all_games_today, unified_picks)

  groups = []
  for w in items:
    if not groups or groups[-1]['label'] != w['group']:
      groups.append({'label': w['group'], 'items': []})
    groups[-1]['items'].append(w)
  types = [t for t in _WHISPER_LABELS if any(w['type'] == t for w in items)]
  return render_template('whispers.html', today_display=today_display, items=items, groups=groups,
                         types=types, type_labels=_WHISPER_LABELS,
                         updated=datetime.now(_ET).strftime('%-I:%M %p'))






@app.route('/history')
def history_page():
  """Manual bet tracking was removed in favor of the paper ledger (every
  model pick logged and graded automatically); old links land there."""
  return redirect(url_for('model_performance', sport=request.args.get('sport', 'MLB').upper()) + '#paper-h')



@app.route('/service-worker.js')
def service_worker():
  """Served from the root path (not /static/service-worker.js) so its default
  scope is the whole app rather than just /static/ — a service worker's scope
  is capped at its own directory unless the server sends a
  Service-Worker-Allowed header, and this is simpler than adding that header."""
  resp = make_response(send_from_directory('static', 'service-worker.js'))
  resp.headers['Content-Type'] = 'application/javascript'
  return resp

@app.route('/dashboard-mockup')
def dashboard_mockup():
  """Static design mockup — desktop layout sketch, not wired to live data.
  Remove once the real redesign lands or is rejected."""
  return render_template('_dashboard_mockup.html')

@app.route('/settings')
def settings_page():
  s = Setting.query.first() or Setting()
  import odds_history
  odds_stats = odds_history.get_storage_stats()
  import discord_alerts
  return render_template('settings.html', settings=s, odds_stats=odds_stats,
                         favorites=_load_favorites(), favorite_sports=FAVORITE_SPORTS,
                         discord_channels=discord_alerts.CHANNELS, discord_alerts=discord_alerts.ALERTS,
                         channel_urls=discord_alerts.channel_urls(s), alert_prefs=discord_alerts.prefs(s))


@app.route('/api/team-names/<sport>')
def api_team_names(sport):
  import team_catalog
  sport = sport.upper()
  if sport not in FAVORITE_SPORTS:
    abort(404)
  return jsonify(team_catalog.get_team_names(sport))


@app.route('/api/favorites', methods=['POST'])
def api_save_favorites():
  data = request.get_json(silent=True) or {}
  clean = {}
  for sport in FAVORITE_SPORTS:
    seen = []
    for name in (data.get(sport) or [])[:50]:
      name = str(name).strip()[:80]
      if name and name not in seen:
        seen.append(name)
    if seen:
      clean[sport] = seen
  s = Setting.query.first()
  if not s:
    s = Setting()
    db.session.add(s)
  s.favorite_teams_json = json.dumps(clean)
  db.session.commit()
  return jsonify({'ok': True, 'favorites': clean})

@app.route('/api/toggle-lines', methods=['POST'])
def api_toggle_lines():
  data = request.get_json(silent=True) or {}
  s = Setting.query.first()
  if not s:
    s = Setting()
    db.session.add(s)
  s.show_lines = bool(data.get('show_lines', True))
  db.session.commit()
  return jsonify({'ok': True, 'show_lines': s.show_lines})

@app.route('/save_settings', methods=['POST'])
def save_settings():
  s = Setting.query.first()
  if not s:
    s = Setting()
    db.session.add(s)
  try:
    s.bankroll = float(request.form.get('bankroll', s.bankroll))
    raw_pct = float(request.form.get('percent_bankroll', s.percent_bankroll * 100))
    s.percent_bankroll = raw_pct / 100.0
  except Exception:
    pass
  try:
    if request.form.get('matchup_damping') not in (None, ''):
      s.matchup_damping = max(0.0, min(1.0, float(request.form['matchup_damping']) / 100.0))
  except ValueError:
    pass
  s.discord_webhook_url = request.form.get('discord_webhook_url', '').strip()
  import discord_alerts
  s.discord_channels_json = json.dumps({
      k: request.form.get(f'discord_channel_{k}', '').strip()
      for k in discord_alerts.CHANNELS if k != 'default'})
  s.alert_prefs_json = json.dumps({k: request.form.get(f'alert_{k}') == 'on' for k in discord_alerts.ALERTS})
  db.session.commit()
  return redirect(url_for('settings_page'))


def _send_alert(alert_key, payload, dedupe_key=None):
  """The one path new Discord alerts should post through: respects the
  user's per-alert toggle, routes to that alert's channel (falling back to
  Default), and — given a dedupe_key — sends each distinct alert once ever
  (AlertSent). Returns True if something was posted. Needs an app context."""
  import discord_alerts
  url = discord_alerts.should_send(Setting.query.first(), alert_key)
  if not url:
    return False
  if dedupe_key and AlertSent.query.filter_by(dedupe_key=dedupe_key).first():
    return False
  status = discord_alerts.post(url, payload)
  if status and status < 300 and dedupe_key:
    db.session.add(AlertSent(alert_key=alert_key, dedupe_key=dedupe_key[:300]))
    db.session.commit()
  return bool(status and status < 300)

@app.route('/api/send-daily-picks', methods=['POST'])
def api_send_daily_picks():
    """Manually trigger the daily picks Discord digest (all sports, same
    content as the noon cron) using each sport's current schedule cache."""
    import discord_alerts
    # Manual send ignores the on/off toggle (you pressed the button) but
    # still posts to the Model channel when one is set.
    webhook = discord_alerts.webhook_for(Setting.query.first(), 'daily_card')
    if not webhook:
        return jsonify({'ok': False, 'error': 'No webhook URL configured'})
    try:
        schedules_by_sport = {
            'MLB':  mlb_api.build_schedule_context(),
            'NHL':  nhl_api.build_schedule_context(),
            'NFL':  (nfl_api.build_week_schedule_context().get('days') or []),
            'CFB':  (cfb_api.build_week_schedule_context().get('days') or []),
            'NBA':  nba_api.build_schedule_context(),
            'WNBA': wnba_api.build_schedule_context(),
            'CBB':  cbb_api.build_schedule_context(),
        }
        _send_daily_recommendations(schedules_by_sport, webhook)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)})


@app.route('/api/test-webhook', methods=['POST'])
def api_test_webhook():
  import requests as _req
  import discord_alerts
  webhook = request.form.get('webhook_url', '').strip()
  channel = discord_alerts.CHANNELS.get(request.form.get('channel', ''), {}).get('label', 'Default')
  if not webhook:
    return jsonify({'ok': False, 'error': 'No URL provided'})
  try:
    r = _req.post(webhook, json={'embeds': [{
        'title':       f'✅ The Bear Den · {channel} channel test',
        'description': f'Alerts routed to the {channel} channel will post here.',
        'color':       0x4ade80,
    }]}, timeout=5)
    return jsonify({'ok': r.status_code < 300})
  except Exception as e:
    return jsonify({'ok': False, 'error': str(e)})
























def _market_qualifies(pick_prob, mkt_implied, amer_odds):
  """Shared bet-worthiness gate for every market (ML/Spread/Total): positive
  Kelly, edge >= 4pts, and a payout floor (b >= 0.25, i.e. no worse than
  roughly -400) so a 'recommendation' never means 'pay through the nose for
  a coin flip'. Returns (edge_pct, kelly, b) or None."""
  if pick_prob is None or mkt_implied is None or amer_odds is None:
    return None
  amer_odds = float(amer_odds)
  b = (amer_odds / 100.0) if amer_odds > 0 else (-100.0 / amer_odds if amer_odds < 0 else 0.0)
  if b < 0.25:
    return None
  kelly = (b * pick_prob - (1 - pick_prob)) / b
  edge = round((pick_prob - mkt_implied) * 100, 1)
  if kelly <= 0 or edge < 4:
    return None
  return edge, kelly, b


# Sports whose model is recorded and graded (game_predictions, Model page)
# but never earns a ★ / Recommendations-list pick. CBB (added 2026-11-02):
# on 2,982 lined 2025-26 games, walk-forward, its moneyline edges of 4-10
# pts ran -12% / -6% ROI against DraftKings closing prices and 10+ pts was
# +1.6% on 290 — no validated edge, so picks stay off until live-graded
# history says otherwise (see cbb_model.py).
_TRACKING_ONLY_SPORTS = {'CBB'}


def _best_market_pick(game):
  """Single source of truth for the site's ★ recommendation, across all three
  markets (ML/Spread/Total) instead of ML alone. A game can only earn a star
  from a market the model has actually been shown to have edge in:
    - ML: every sport (the original win-prob model).
    - Spread: only spread_model.VALIDATED_SPORTS (none today) — spread_model's
      independent regression hasn't beaten break-even out-of-sample anywhere
      else (see spread_model.py).
    - Total: only sports _TOTAL_CONFIDENCE_CAP doesn't flag 'unproven' (NFL,
      CFB, NBA, WNBA) — MLB/NHL's total fits are weak pre-ship R² with no
      live-graded track record yet (see _total_confidence_tier).
  Of whichever markets clear the bar (Kelly>0, edge>=4pts, payout b>=0.25),
  the one with the largest edge wins — a game earns at most one star.
  Returns None, or {market, side, abbr, label, edge, kelly, amer_odds, ev_pct,
  pick_rank}."""
  if not game or game.get('status') in ('Final', 'Live'):
    return None
  sport = game.get('sport')
  if sport in _TRACKING_ONLY_SPORTS:
    return None
  model = game.get('model') or {}
  odds  = game.get('odds') or {}
  home  = game.get('home') or {}
  away  = game.get('away') or {}
  home_abbr = home.get('abbrev') or home.get('abbr') or ''
  away_abbr = away.get('abbrev') or away.get('abbr') or ''
  candidates = []

  # ── Moneyline ──
  h_imp, a_imp = odds.get('home_implied'), odds.get('away_implied')
  if model and h_imp is not None and a_imp is not None:
    favors_home = h_imp >= a_imp
    if 'final_home_prob' in model:
      pick_prob = model.get('final_home_prob') if favors_home else model.get('final_away_prob')
    else:
      pick_prob = model.get('home_prob') if favors_home else model.get('away_prob')
    mkt_implied = h_imp if favors_home else a_imp
    amer_odds   = odds.get('home_best') if favors_home else odds.get('away_best')
    q = _market_qualifies(pick_prob, mkt_implied, amer_odds)
    if q and sport == 'NHL' and not _nhl_ml_gate_passes(q[0], amer_odds):
      q = None
    if q and sport == 'NBA' and not _nba_ml_gate_passes(amer_odds):
      q = None
    if q:
      edge, kelly, b = q
      abbr = home_abbr if favors_home else away_abbr
      candidates.append({'market': 'ml', 'side': 'home' if favors_home else 'away',
                          'abbr': abbr, 'label': f'{abbr} ML', 'edge': edge, 'kelly': kelly,
                          'amer_odds': amer_odds, 'ev_pct': round((b * pick_prob - (1 - pick_prob)) * 100, 1),
                          'pick_rank': (home if favors_home else away).get('rank_display'),
                          'pips': _confidence_pips(sport, 'ml', pick_prob)})

  # ── Spread ──
  factors     = model.get('factors')
  home_spread = odds.get('home_spread')
  home_cover  = _effective_spread_cover_prob(sport, model, factors, home_spread)
  if home_cover is not None:
    hp_price, ap_price = odds.get('home_spread_price'), odds.get('away_spread_price')
    if home_cover is not None and hp_price is not None and ap_price is not None:
      vf_h, vf_a = _vig_free_implied(hp_price, ap_price)
      if vf_h is not None:
        # Side with the edge over the vig-free price, not the side above 50%:
        # on a ±1.5 line that is always the +1.5 side, whatever the model says.
        favors_home = home_cover >= vf_h
        pick_prob   = home_cover if favors_home else (1 - home_cover)
        pick_prob   = _spread_movement_adjusted_prob(pick_prob, game.get('spread_movement_profile'), sport)
        pick_prob   = _spread_dow_adjusted_prob(pick_prob, game.get('dow'), sport)
        mkt_implied = vf_h if favors_home else vf_a
        amer_odds   = hp_price if favors_home else ap_price
        q = _market_qualifies(pick_prob, mkt_implied, amer_odds)
        # Spread Omen Score floor — backtest on 982 resolved NHL picks showed
        # score < _SPREAD_OMEN_FLOOR running -39.7% ROI (n=54) while every
        # higher bucket cleared +8% to +24%. No-op outside VALIDATED_SPORTS,
        # where _spread_omen_score always returns 0 (would wrongly fail
        # every pick rather than skipping a meaningless check).
        if q and sport in spread_model.VALIDATED_SPORTS:
          sts = _spread_omen_score(sport, factors, home_spread, hp_price, ap_price)
          if sts < _SPREAD_OMEN_FLOOR:
            q = None
        if q and sport == 'NHL' and not _nhl_spread_gate_passes(amer_odds):
          q = None
        if q:
          edge, kelly, b = q
          abbr = home_abbr if favors_home else away_abbr
          val  = home_spread if favors_home else -home_spread
          label = f"{abbr} {'+' if val > 0 else ''}{val:g}"
          candidates.append({'market': 'spread', 'side': 'home' if favors_home else 'away',
                              'abbr': abbr, 'label': label, 'edge': edge, 'kelly': kelly,
                              'amer_odds': amer_odds, 'ev_pct': round((b * pick_prob - (1 - pick_prob)) * 100, 1),
                              'pick_rank': (home if favors_home else away).get('rank_display'),
                              # No pips here (unlike ml/total): _market_chips.html's spread
                              # confidence/pips are keyed on the model's implied MARGIN in
                              # points (spread_confidence_tiers' cutoffs are point values,
                              # e.g. [1.5,3,5,7,9]), not a 0-100% probability like ml/total
                              # share — _confidence_pips's pick_prob input would silently
                              # compare the wrong scale. Replicating margin derivation here
                              # (spread_model.predict_margin for VALIDATED_SPORTS vs
                              # spread_proxy.implied_margin otherwise, same branch
                              # _market_chips.html's mc_sp_validated takes) is a real
                              # TODO, not done here to avoid shipping a wrong pip count.
                              'pips': None})

  if not candidates:
    return None
  return max(candidates, key=lambda c: c['edge'])


def _mlb_star_pick(game):
  """Backward-compatible ML-only wrapper around _best_market_pick, kept for
  the 'Today's Recommendations' Omen Score table (all_candidates/best_bets
  above), which is built entirely from ML win-prob/Kelly data — a spread or
  total star would have nothing meaningful to show in those columns. Use
  _best_market_pick directly wherever the recommendation can be any market
  (the ★ badge on the card header, and the non-MLB Recommendations list).
  Returns the picked team's abbrev, or None if ML alone doesn't earn a star."""
  model, odds = game.get('model'), game.get('odds')
  if not model or game.get('status') in ('Final', 'Live') or not odds:
    return None
  h_imp, a_imp = odds.get('home_implied'), odds.get('away_implied')
  if h_imp is None or a_imp is None:
    return None
  favors_home = (h_imp * 100) >= 50
  team_pct = (h_imp * 100) if favors_home else (100 - h_imp * 100)
  amer = odds.get('home_best') if favors_home else odds.get('away_best')
  if amer is None:
    return None
  amer = float(amer)
  b = (amer / 100.0) if amer > 0 else (-100.0 / amer if amer < 0 else 0.0)
  if b <= 0:
    return None
  if 'final_home_prob' in model:
    fav_prob = model.get('final_home_prob') if favors_home else model.get('final_away_prob')
  else:
    fav_prob = model.get('home_prob') if favors_home else model.get('away_prob')
  if fav_prob is None:
    return None
  kelly = (b * fav_prob - (1 - fav_prob)) / b
  edge = round((fav_prob * 100) - team_pct, 1)
  if kelly > 0 and edge >= 4 and b >= 0.25:
    home = game.get('home') or {}
    away = game.get('away') or {}
    return (home.get('abbrev') or home.get('abbr')) if favors_home else (away.get('abbrev') or away.get('abbr'))
  return None


app.jinja_env.globals['best_market_pick'] = _best_market_pick


def _injury_last_refreshed(sport):
  """Most recent InjuryStatus.updated_at for this sport, ET-formatted, or
  None if nothing's been ingested yet. Surfaces when the injury snapshot
  powering today's grading actually last changed — now that nhl_api.py's
  per-game injury fetch is gated behind has_injury_snapshot() (and NFL's
  injury data always rides along with its already-cached weather fetch),
  neither sport hits ESPN for injuries on a plain page load once today's
  snapshot exists, so this replaces that live check as the user-visible
  freshness signal."""
  ts = db.session.query(db.func.max(InjuryStatus.updated_at)).filter_by(sport=sport.upper()).scalar()
  if not ts:
    return None
  if ts.tzinfo is None:
    ts = ts.replace(tzinfo=timezone.utc)
  return _fmt(ts.astimezone(_ET), '%-I:%M %p ET')


app.jinja_env.globals['injury_last_refreshed'] = _injury_last_refreshed


def _mlb_candidates(schedule):
  """Pure MLB omen-score candidate list, built from a schedule (list of
  {'games': [...]}) with no DB writes — shared by mlb_schedule() (which
  persists daily_rank / stamps game['rec'] itself afterward, then filters
  this list down to best_bets via _mlb_star_pick once that stamping has
  happened) and the cross-sport Today hub (which just needs the ranking
  for display, unstamped). Returns all_candidates, sorted and ranked."""
  import odds_history as _oh_mv

  # Build candidate list.
  # Preview games: use live schedule data (model + odds) for a fresh omen score.
  # Live/Final games: use stored pre-game data from GamePrediction so omen scores
  # reflect the board state at game start and never shift after the game begins.
  # Live/Final lookups are batched via _fetch_predictions_map rather than one
  # query per game — same N+1 fix as _upsert_predictions/_attach_graded_results.
  preds = _fetch_predictions_map(schedule, 'MLB')
  all_candidates = []
  for day in (schedule or []):
    for game in day.get('games', []):
      status    = game.get('status', 'Preview')
      gdate     = _et_date(game.get('game_time_utc') or '')
      home_obj  = game.get('home') or {}
      away_obj  = game.get('away') or {}
      home_name = home_obj.get('name', '')
      away_name = away_obj.get('name', '')

      if status == 'Preview':
        model = game.get('model')
        odds  = game.get('odds')
        if not model or not odds:
          continue
        hp, ap       = model.get('home_prob', 0.5), model.get('away_prob', 0.5)
        h_odds       = odds.get('home_best', 0)
        a_odds       = odds.get('away_best', 0)
        h_imp        = odds.get('home_implied', 0.5)
        a_imp        = odds.get('away_implied', 0.5)
        factors_json = model.get('factors_json') or json.dumps(model.get('factors', []))
      else:
        # Live / Final: reconstruct from stored pre-game snapshot
        stored = preds.get((gdate, home_name, away_name))
        if not stored or stored.home_prob is None or not stored.home_odds:
          continue
        hp, ap = stored.home_prob, stored.away_prob or (1.0 - stored.home_prob)
        h_odds = stored.home_odds
        a_odds = stored.away_odds or 0
        vf_h, vf_a = _vig_free_implied(h_odds, a_odds)
        h_imp        = vf_h or 0.5
        a_imp        = vf_a or 0.5
        factors_json = stored.factors_json or '[]'

      if hp >= ap:
        pick_abbr   = home_obj.get('abbr', '')
        pick_prob   = hp
        mkt_implied = h_imp
        amer_odds   = h_odds
        bet_side    = 'home'
      else:
        pick_abbr   = away_obj.get('abbr', '')
        pick_prob   = ap
        mkt_implied = a_imp
        amer_odds   = a_odds
        bet_side    = 'away'
      edge = round((pick_prob - mkt_implied) * 100, 1)

      # Movement profile — computed live (not read from GamePrediction) so it
      # reflects partial-day snapshot history as it accumulates. Classified
      # before adj_prob so its logit correction (see _movement_adjusted_prob)
      # actually feeds adj_edge/EV%/Kelly below, instead of being computed
      # too late to matter (as it used to be, feeding only the no-op
      # _unified_score call).
      game_start = None
      _utc_raw = game.get('game_time_utc', '')
      if _utc_raw:
        try:
          game_start = datetime.fromisoformat(_utc_raw.replace('Z', '+00:00'))
        except Exception:
          game_start = None
      movement_profile, movement_pct = _oh_mv.classify_movement(
          'baseball_mlb', home_name, away_name, bet_side == 'home', game_start)

      adj_prob = _consensus_adjusted_prob(pick_prob, factors_json, hp >= ap, sport='MLB')
      adj_prob = _movement_adjusted_prob(adj_prob, movement_profile, sport='MLB')
      adj_prob = _dow_adjusted_prob(adj_prob, _dow_label(gdate), sport='MLB')
      adj_edge = round((adj_prob - mkt_implied) * 100, 1)

      k_b  = (amer_odds / 100.0) if amer_odds > 0 else ((-100.0 / amer_odds) if amer_odds < 0 else 0)
      k_f  = ((k_b * adj_prob - (1 - adj_prob)) / k_b) if k_b > 0 else 0
      ev_pct = round((k_b * adj_prob - (1 - adj_prob)) * 100, 1) if k_b > 0 else 0.0
      div  = abs(adj_edge)
      if div >= 15:    k_f_adj = k_f * 0.25
      elif div >= 10:  k_f_adj = k_f * 0.5
      else:            k_f_adj = k_f
      if k_f_adj >= 0.10:   k_label, k_cls = 'A', 'kelly-strong'
      elif k_f_adj >= 0.05: k_label, k_cls = 'B', 'kelly-value'
      elif k_f_adj > 0:     k_label, k_cls = 'C', 'kelly-lean'
      else:                  k_label, k_cls = '–', 'edge-neg'

      # Line movement: pick's vig-free implied prob vs opening line (Preview only)
      line_move_val = 0.5
      line_move_pct = None
      if status == 'Preview':
        open_h = odds.get('opening_home')
        open_a = odds.get('opening_away')
        if open_h and open_a:
          vf_h_open, vf_a_open = _vig_free_implied(open_h, open_a)
          if vf_h_open is not None:
            pick_open = vf_h_open if bet_side == 'home' else vf_a_open
            pick_curr = h_imp    if bet_side == 'home' else a_imp
            line_move_pct = round((pick_curr - pick_open) * 100, 2)
            line_move_val = max(0.0, min(1.0, 0.5 + line_move_pct / 10.0))

      omen_detail = _omen_score(hp, h_odds, a_odds, factors_json, sport='MLB', detail=True)
      trust, score_kind = _primary_score(omen_detail, 'MLB', line_move_pct=line_move_pct)

      # movement_profile/movement_pct were already classified above (before
      # adj_prob, so the correction could actually apply). unified_score is
      # display-only (sorting keys off the primary score — Phantom for MLB,
      # see _PHANTOM_SPORTS) but kept for the schedule page's existing columns.
      unified = _unified_score(omen_detail, line_move_val, _movement_value(movement_profile, sport='MLB'), amer_odds)

      # Both probable starters must be officially announced. Until then, the
      # model is filling SP-dependent factors (SIERA, K%, BB%, Barrel%, Whiff%)
      # with team-average fallbacks instead of the actual starter — any edge
      # computed off that is comparing a generic placeholder against a market
      # that may already know who's pitching. Deprioritize rather than hide:
      # still shown, just sorted below every confirmed-SP game regardless of
      # score, and never eligible for the higher-bar Pick of the Day slot.
      sp_confirmed = bool(home_obj.get('pitcher')) and bool(away_obj.get('pitcher'))

      outcome = None
      if status == 'Final':
        ls  = (game.get('linescore') or {}).get('totals', {})
        h_r = ls.get('home', {}).get('r', 0) or 0
        a_r = ls.get('away', {}).get('r', 0) or 0
        if h_r or a_r:
          outcome = 'W' if ((hp >= ap) == (h_r > a_r)) else 'L'

      all_candidates.append({
        'away_abbr':     away_obj.get('abbr', ''),
        'home_abbr':     home_obj.get('abbr', ''),
        'home_name':     home_name,
        'away_name':     away_name,
        'game_date':     gdate,
        'pick_abbr':     pick_abbr,
        'pick_logo':     home_obj.get('logo_url', '') if bet_side == 'home' else away_obj.get('logo_url', ''),
        'bet_side':      bet_side,
        'edge':          edge,
        'adj_edge':      adj_edge,
        'model_prob':    round(pick_prob * 100, 1),
        'adj_prob':      round(adj_prob * 100, 1),
        'mkt_implied':   round(mkt_implied * 100, 1),
        'amer_odds':     amer_odds,
        'k_label':       k_label,
        'k_cls':         k_cls,
        'k_f_adj':       k_f_adj,
        'omen_score':   trust,
        'score_kind':   score_kind,
        'omen_detail':     omen_detail,
        'ev_pct':        ev_pct,
        'unified_score': unified,
        'sp_confirmed':  sp_confirmed,
        'line_move_pct': line_move_pct,
        'movement_profile': movement_profile,
        'movement_pct':     movement_pct,
        'game_time_utc': game.get('game_time_utc', ''),
        'pick_name':     home_name if bet_side == 'home' else away_name,
        'status':        status,
        'outcome':       outcome,
        'live':          _rec_live(game, 'ml', bet_side, 0.0),
      })

  # Unconfirmed-SP games sort below every confirmed-SP game regardless of
  # score (see sp_confirmed comment above) — primary-score order (Phantom
  # for MLB, see _PHANTOM_SPORTS) still applies within each group.
  all_candidates.sort(key=lambda x: (not x['sp_confirmed'], -x['omen_score']))
  for i, b in enumerate(all_candidates):
    b['rank'] = i + 1

  return all_candidates


def _mlb_best_bets(schedule, all_candidates):
  """Filters all_candidates down to the games that earn a ★ per
  _mlb_star_pick — call this AFTER game['model'].final_*_prob has been
  stamped (mlb_schedule does that; the Today hub calls this unstamped,
  which falls back to raw model.home_prob/away_prob — see _mlb_star_pick)."""
  _star_keys = set()
  for day in (schedule or []):
    for game in day.get('games', []):
      if _mlb_star_pick(game):
        _star_keys.add(f"{game['away']['abbr']}@{game['home']['abbr']}")
  return [b for b in all_candidates if f"{b['away_abbr']}@{b['home_abbr']}" in _star_keys]


@app.route('/mlb')
def mlb_schedule():
  day_nav = _build_day_nav(request.args.get('offset', default=0, type=int))
  schedule = mlb_api.build_schedule_context(target_date=day_nav['date'])
  from odds_api import _normalize
  import odds_history as _oh_mv
  import re as _re

  _upsert_predictions(schedule, 'MLB')
  _attach_graded_results(schedule, 'MLB')
  _mark_favorites(schedule, 'MLB')
  # ML movement is handled inline by _mlb_candidates below (its own
  # omen-score pipeline, not model.final_home_prob), but spread/total
  # movement isn't — MLB's spread/total ★ picks and chips go through the
  # same shared _best_market_pick every other sport uses, so MLB needs this
  # stamping too for those two markets.
  _stamp_movement(schedule, 'MLB')
  _stamp_dow(schedule, 'MLB')
  all_candidates = _mlb_candidates(schedule)

  # Persist ranks: pre-game ranks update on every load (shift as games start);
  # Live games get their rank-at-start captured once and never overwritten.
  # Final games are skipped — their outcome is already recorded by _upsert_predictions.
  try:
    _rank_preds = _fetch_predictions_map(schedule, 'MLB')
    for b in all_candidates:
      if b['status'] not in ('Preview', 'Live'):
        continue
      pred = _rank_preds.get((b['game_date'], b['home_name'], b['away_name']))
      if not pred:
        continue
      if b['status'] == 'Preview':
        pred.daily_rank = b['rank']
      elif pred.daily_rank is None and pred.home_won is None:
        pred.daily_rank = b['rank']
    db.session.commit()
  except Exception:
    db.session.rollback()

  # Stamp each game with its rec rank, omen score, and adj_prob for bet URLs
  _rec_idx = {f"{b['away_abbr']}@{b['home_abbr']}": b for b in all_candidates}
  for day in (schedule or []):
    for game in day.get('games', []):
      key = f"{game['away']['abbr']}@{game['home']['abbr']}"
      if key in _rec_idx:
        b = _rec_idx[key]
        game['rec'] = {
            'rank':        b['rank'],
            'k_label':     b['k_label'],
            'k_cls':       b['k_cls'],
            'adj_edge':    b['adj_edge'],
            'omen_score': b['omen_score'],
        }
        # So the shared MOVE chip in _market_chips.html (game.movement_profile)
        # works on MLB cards too — the other 5 sports get this from
        # _stamp_movement instead, since MLB builds its own candidates inline.
        game['movement_profile'] = b['movement_profile']
        game['movement_pct']     = b['movement_pct']
        # Inject adj_prob into the model dict so bet URLs can use it
        if game.get('model'):
          fav_home = b['bet_side'] == 'home'
          adj = b['adj_prob'] / 100.0
          game['model']['adj_home_prob'] = round(adj if fav_home else 1.0 - adj, 4)
          game['model']['adj_away_prob'] = round(adj if not fav_home else 1.0 - adj, 4)
          # Final probability = what the New Bet form ends up with (60% adjusted
          # model / 40% rank-bucket win rate, see /api/empirical_info). The ★
          # recommendation reads this so it can't say "bet" when Kelly says skip.
          _bkt = _UNIFIED_RANK_STATS.get('MLB', {}).get(_unified_rank_bucket(b['rank']) or '')
          final = round(0.6 * adj + 0.4 * (_bkt['wr'] / 100.0), 4) if _bkt else adj
          game['model']['final_home_prob'] = round(final if fav_home else 1.0 - final, 4)
          game['model']['final_away_prob'] = round(final if not fav_home else 1.0 - final, 4)
      else:
        game['rec'] = None

  # "Today's Recommendations" table shows exactly the games that get a ★
  # on their own card below — computed with _mlb_star_pick, the same
  # kelly/edge/payout-floor rule as _edge_star.html's edge_pick macro, now
  # that every game's model.final_*_prob has been stamped above.
  best_bets = _mlb_best_bets(schedule, all_candidates)

  import odds_api as _oa
  odds_last_fetch = _oa.get_last_fetch_time()
  odds_next_fetch = _oa.get_next_fetch_time()

  try:
    slate = slate_overview.build(schedule[0]['games'], 'mlb') if schedule else None
  except Exception:
    app.logger.exception('slate overview failed')
    slate = None

  resp = make_response(render_template('mlb_schedule.html', schedule=schedule, best_bets=best_bets,
                         day_nav=day_nav, odds_last_fetch=odds_last_fetch,
                         odds_next_fetch=odds_next_fetch, subnav_sport='MLB', slate=slate))
  return _set_last_sport_cookie(resp, 'MLB')

def _splits_agg(rows):
  if not rows:
    return None
  wins = total = 0
  roi_vals = []
  for p in rows:
    fav_home = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    total += 1
    if model_won:
      wins += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    try:
      o = int(pick_odds)
      profit = o / 100.0 if o > 0 else 100.0 / (-o)
      roi_vals.append(profit if model_won else -1.0)
    except (TypeError, ValueError):
      pass
  return {
      'count':    total,
      'win_rate': round(wins / total * 100, 1),
      'avg_roi':  round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None,
  }


_SPLITS_CACHE = {}
_SPLITS_TTL = 1800  # 30 min — graded rows only change as games finish, so
                     # there's no need to re-scan this sport's full history
                     # (with a datetime.strptime + team_venues lookup per row)
                     # on every single game-detail page view.

def _similar_games_splits_aggregates(sport):
  """Per-sport baseline/day-of-week/travel-bucket win-rate aggregates for
  _similar_games_splits, built from every graded row at most once per
  _SPLITS_TTL instead of on every game-detail page load."""
  now = time.time()
  cached = _SPLITS_CACHE.get(sport)
  if cached and now - cached[1] < _SPLITS_TTL:
    return cached[0]

  graded = GamePrediction.query.filter_by(sport=sport).filter(
      GamePrediction.home_won.isnot(None)).all()
  graded = [p for p in graded if p.home_odds and p.away_odds]

  result = {'baseline': _splits_agg(graded), 'by_dow': {}, 'by_travel': {}}

  if result['baseline']:
    _dow_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    dow_buckets = {}
    for p in graded:
      try:
        lbl = _dow_order[datetime.strptime(p.game_date, '%Y-%m-%d').weekday()]
      except (TypeError, ValueError):
        continue
      dow_buckets.setdefault(lbl, []).append(p)
    for lbl, rows in dow_buckets.items():
      agg = _splits_agg(rows)
      if agg:
        agg['label'] = lbl
        result['by_dow'][lbl] = agg

    _venue_sport = {'NFL': 'nfl', 'MLB': 'mlb'}.get(sport)
    if _venue_sport:
      def _travel_bucket(miles):
        if miles < 300:  return 'Regional (<300mi)'
        if miles < 1000: return '300–1000mi'
        if miles < 2000: return '1000–2000mi'
        return '2000mi+'

      travel_buckets = {}
      for p in graded:
        a = team_venues.abbr_from_name(p.away_team, _venue_sport)
        h = team_venues.abbr_from_name(p.home_team, _venue_sport)
        if not a or not h:
          continue
        m = team_venues.travel_miles(a, h, _venue_sport)
        if m is None:
          continue
        travel_buckets.setdefault(_travel_bucket(m), []).append(p)
      for lbl, rows in travel_buckets.items():
        agg = _splits_agg(rows)
        if agg:
          agg['label'] = lbl
          result['by_travel'][lbl] = agg

  _SPLITS_CACHE[sport] = (result, now)
  return result


def _similar_games_splits(detail):
  """Historical win-rate/ROI for this sport's graded picks, filtered down to
  games sharing this matchup's day-of-week and (NFL/MLB only, team_venues.py's
  coverage) travel-distance bucket. Same source data and bucket definitions as
  /model's "Situational Splits" (app.py's dow_stats/travel_stats, added in
  475d2c5) — just sliced to the one bucket this game falls in, for the
  game-detail page's right rail. Exploratory context only, not fed into any
  score/recommendation; see "only surface validated/consistent-edge picks" —
  thin samples are shown with their count so the reader can judge for themselves.
  Aggregates come from _similar_games_splits_aggregates's TTL cache; only the
  current matchup's own travel-miles lookup runs per request."""
  sport = detail.get('game', {}).get('league')
  game_date = _et_date(detail.get('game', {}).get('kickoff_utc') or '')
  home_abbr = detail.get('teams', {}).get('home', {}).get('abbr')
  away_abbr = detail.get('teams', {}).get('away', {}).get('abbr')
  if not sport or not game_date:
    return None

  agg = _similar_games_splits_aggregates(sport)
  baseline = agg['baseline']
  if baseline is None:
    return None
  out = {'baseline': baseline}

  _dow_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
  try:
    dlbl = _dow_order[datetime.strptime(game_date, '%Y-%m-%d').weekday()]
  except (TypeError, ValueError):
    dlbl = None
  if dlbl and dlbl in agg['by_dow']:
    out['dow'] = agg['by_dow'][dlbl]

  _venue_sport = {'NFL': 'nfl', 'MLB': 'mlb'}.get(sport)
  if _venue_sport and home_abbr and away_abbr:
    def _travel_bucket(miles):
      if miles < 300:  return 'Regional (<300mi)'
      if miles < 1000: return '300–1000mi'
      if miles < 2000: return '1000–2000mi'
      return '2000mi+'

    miles = team_venues.travel_miles(away_abbr, home_abbr, _venue_sport)
    if miles is not None:
      tlbl = _travel_bucket(miles)
      if tlbl in agg['by_travel']:
        travel_agg = dict(agg['by_travel'][tlbl])
        travel_agg['miles'] = miles
        out['travel'] = travel_agg

  if 'dow' not in out and 'travel' not in out:
    return None
  return out

@app.route('/api/game/<sport>/<game_id>/feed')
def api_game_feed(sport, game_id):
  """Normalized plays / box score / win probability / MLB at-bat for one
  game (game_feed.get_feed) — polled every 30s by Game Center while live."""
  import game_feed
  data = game_feed.get_feed(sport, game_id)
  if data is None:
    return jsonify({'error': 'unavailable'}), 502
  return jsonify(data)


@app.route('/mlb/game/<game_id>')
def mlb_game_detail_page(game_id):
  detail = mlb_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('mlb_schedule'))

  game, _date_str = mlb_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None
  # Linescore now renders in game_detail.html's hero for every sport (see
  # game_center_extras), so _mlb_linescore.html is no longer appended here.
  # Box score now lives in game_detail.html's Box score tab for every sport
  # (game_feed.py via /api/game/<sport>/<id>/feed), replacing
  # _mlb_boxscore.html / _nba_live_boxscore.html.
  extra = ['_mlb_pitchers_panel.html']

  return render_template('game_detail.html', detail=detail, game=game,
                          subnav_sport='MLB',
                          schedule_endpoint='mlb_schedule',
                          extra_panels=extra,
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

_SPORT_META = {

  'MLB': {'emoji': '⚾', 'schedule_endpoint': 'mlb_schedule', 'baseline': '~54% (home field)'},
  'NHL': {'emoji': '🏒', 'schedule_endpoint': 'nhl_schedule', 'baseline': '~54% (home ice)'},
  'NFL': {'emoji': '🏈', 'schedule_endpoint': 'nfl_schedule', 'baseline': '~57% (home field)'},
  'CFB': {'emoji': '🎓', 'schedule_endpoint': 'cfb_schedule', 'baseline': '~59% (home field)'},
  'NBA': {'emoji': '🏀', 'schedule_endpoint': 'nba_schedule', 'baseline': '~58-60% (home court)'},
  'WNBA': {'emoji': '🏀', 'schedule_endpoint': 'wnba_schedule', 'baseline': '~53-54% (home court)'},
  'CBB': {'emoji': '🏀', 'schedule_endpoint': 'cbb_schedule', 'baseline': '~65% (home court, non-neutral D1 games)'},

}
_MODEL_SPORTS = list(_SPORT_META.keys())


def _model_findings(buckets, pip_stats, factor_stats, min_n=30):
  """'What the body says' on the Model page — plain-language flags pulled
  from the calibration buckets, pip buckets and factor correlations already
  computed for the page. Only buckets with min_n+ games are judged, so a
  thin bucket never headlines. Each finding names the tab it comes from."""
  out = []
  cal = [b for b in (buckets or []) if b.get('count') and b.get('count') >= min_n and b.get('error') is not None]
  for b in sorted(cal, key=lambda b: b['error'])[:2]:
    if b['error'] <= -5:
      out.append({'tag': 'Overconfident', 'kind': 'bad', 'tab': 'cal',
                  'title': f"{b['label']} picks won {b['actual']}%, {abs(b['error'])} points under (n={b['count']}).",
                  'detail': 'The model is more sure than the results back up in this range.'})
  for b in sorted(cal, key=lambda b: -b['error'])[:1]:
    if b['error'] >= 5:
      out.append({'tag': 'Underconfident', 'kind': 'good', 'tab': 'cal',
                  'title': f"{b['label']} picks won {b['actual']}%, {b['error']} points over (n={b['count']}).",
                  'detail': 'Results beat the stated confidence here — the model may be underselling these.'})
  for b in cal:
    if abs(b['error']) < 2 and b.get('avg_roi') is not None and b['avg_roi'] <= -5:
      out.append({'tag': 'Priced in', 'kind': 'warn', 'tab': 'cal',
                  'title': f"{b['label']} picks are calibrated ({'+' if b['error'] > 0 else ''}{b['error']}) but return {b['avg_roi']}% ROI.",
                  'detail': 'Right about who wins, wrong about the price: the market already has these.'})
      break
  pips = [p for p in (pip_stats or []) if p.get('count') and p['count'] >= min_n]
  rois = [p for p in pips if p.get('avg_roi') is not None]
  if len(rois) >= 2:
    best, worst = max(rois, key=lambda p: p['avg_roi']), min(rois, key=lambda p: p['avg_roi'])
    if best['avg_roi'] > 0 and best['pips'] < worst['pips']:
      out.append({'tag': 'Value', 'kind': 'good', 'tab': 'pips',
                  'title': f"Low-pip picks pay best: {best['pips']}/6 returns {'+' if best['avg_roi'] > 0 else ''}{best['avg_roi']}% ROI while {worst['pips']}/6 returns {worst['avg_roi']}%.",
                  'detail': 'The model finds value where the market disagrees, not where it is most sure.'})
  for prev, cur in zip(pips, pips[1:]):
    if cur['win_rate'] < prev['win_rate']:
      out.append({'tag': 'Scale break', 'kind': 'warn', 'tab': 'pips',
                  'title': f"{cur['pips']} pips ({cur['win_rate']}%) wins less often than {prev['pips']} pips ({prev['win_rate']}%).",
                  'detail': f"The pip scale isn't adding signal between {prev['pips']} and {cur['pips']}."})
      break
  facs = [f for f in (factor_stats or []) if f.get('n') and f['n'] >= min_n]
  if facs:
    dead = min(facs, key=lambda f: abs(f['corr']))
    top = max(facs, key=lambda f: f['corr'])
    if abs(dead['corr']) < 0.05:
      out.append({'tag': 'Dead weight', 'kind': '', 'tab': 'factors',
                  'title': f"{dead['label']} has almost no link to outcomes (r = {'+' if dead['corr'] >= 0 else ''}{dead['corr']}, n={dead['n']:,}).",
                  'detail': f"Candidate to down-weight or drop. {top['label']} ({'+' if top['corr'] >= 0 else ''}{top['corr']}) carries the most signal."})
    for f in facs:
      if f['corr'] < -0.05:
        out.append({'tag': 'Backfiring', 'kind': 'bad', 'tab': 'factors',
                    'title': f"{f['label']} currently points the wrong way (r = {f['corr']}, n={f['n']:,}).",
                    'detail': 'Its contribution correlates with the home team losing in this sample.'})
        break
  return out[:6]


app.jinja_env.globals['model_findings'] = _model_findings


@app.template_filter('regex_first_number')
def _regex_first_number(text):
  """'~54% (home field)' -> 54.0; '~58-60%' -> 58.0; None when absent."""
  m = re.search(r'\d+(?:\.\d+)?', text or '')
  return float(m.group()) if m else None

def _rb_extract_ml(p, sport):
  """Per-row extraction for the moneyline market: returns
  (pick_prob, mkt_implied, amer_odds, won, pick_label, opp_label) or None if
  this row can't be evaluated. MLB probabilities get the same consensus
  calibration the live star uses (the rank-history blend isn't stored, so it
  isn't replayed)."""
  if p.home_prob is None or not p.home_odds or not p.away_odds:
    return None
  vf_h, vf_a = _vig_free_implied(p.home_odds, p.away_odds)
  if vf_h is None:
    return None
  fav_home = vf_h >= 0.5
  prob = p.home_prob if fav_home else (p.away_prob if p.away_prob is not None else 1.0 - p.home_prob)
  if sport == 'MLB':
    raw_fav = p.home_prob if p.home_prob >= 0.5 else 1.0 - p.home_prob
    adj = _consensus_adjusted_prob(raw_fav, p.factors_json, p.home_prob >= 0.5, sport='MLB')
    # adjustment is defined for the model's pick side; mirror it onto the favorite
    prob = adj if (p.home_prob >= 0.5) == fav_home else 1.0 - adj
  amer = p.home_odds if fav_home else p.away_odds
  mkt = vf_h if fav_home else vf_a
  won = bool(p.home_won) == fav_home
  pick = p.home_team if fav_home else p.away_team
  opp = p.away_team if fav_home else p.home_team
  return prob, mkt, amer, won, pick, opp


def _rb_extract_spread(p, sport):
  """Per-row extraction for the spread market (spread_proxy cover prob vs the
  odds_api line captured at prediction time). Only meaningful for
  spread_model.VALIDATED_SPORTS, gated by the caller."""
  if p.spread_cover_prob is None or not p.spread_home_price or not p.spread_away_price or p.spread_covered is None:
    return None
  vf_h, vf_a = _vig_free_implied(p.spread_home_price, p.spread_away_price)
  if vf_h is None:
    return None
  fav_home = p.spread_cover_prob >= vf_h   # edge side, as _best_market_pick picks it
  prob = p.spread_cover_prob if fav_home else 1.0 - p.spread_cover_prob
  amer = p.spread_home_price if fav_home else p.spread_away_price
  mkt = vf_h if fav_home else vf_a
  won = bool(p.spread_covered) == fav_home
  line = p.spread_pick_line if p.spread_pick_line is not None else 0.0
  val = line if fav_home else -line
  team = p.home_team if fav_home else p.away_team
  pick = f"{team} {'+' if val > 0 else ''}{val:g}"
  opp = p.away_team if fav_home else p.home_team
  return prob, mkt, amer, won, pick, opp


_RB_EXTRACTORS = {'moneyline': _rb_extract_ml, 'spread': _rb_extract_spread}


# Deploy date of the market-edge-shrink/team-bias snapshot persistence fix:
# those snapshot files lived next to the source code and were baked into the
# Docker image, so every git-pull-and-rebuild deploy silently reset the live
# recalibrated rate back to whatever was last committed, discarding
# corrections in between (see market_edge_calibration.py). Picks from before
# this date may have been made under a stale, under-shrunk rate; the ★
# history below reports its headline stats only from this cutoff forward so
# a now-fixed infra bug doesn't keep dragging down the numbers, while still
# keeping the full history available underneath.
_CALIBRATION_FIX_DATE = '2026-10-20'


def _rb_stats_block(rows):
  """Record/ROI/cum/by-month summary over an already-filtered list of ★ rows
  (see _recommended_bets_history) — shared so the all-time and
  since-calibration-fix blocks compute identically."""
  n = len(rows)
  if not n:
    return None
  wins = sum(1 for r in rows if r['won'])
  units = sum(r['profit'] for r in rows)
  cum, running = [], 0.0
  for r in rows:
    running += r['profit']
    cum.append(round(running, 2))
  months = {}
  for r in rows:
    m = months.setdefault(r['date'][:7], {'month': r['date'][:7], 'n': 0, 'w': 0, 'units': 0.0})
    m['n'] += 1
    m['w'] += 1 if r['won'] else 0
    m['units'] += r['profit']
  by_month = []
  for m in sorted(months.values(), key=lambda x: x['month'], reverse=True):
    by_month.append({'month': m['month'], 'n': m['n'], 'record': f"{m['w']}-{m['n'] - m['w']}",
                     'win_rate': round(100 * m['w'] / m['n'], 1),
                     'units': round(m['units'], 2), 'roi': round(100 * m['units'] / m['n'], 1)})
  return {
      'n': n, 'wins': wins, 'losses': n - wins,
      'win_rate': round(100 * wins / n, 1),
      'units': round(units, 2), 'roi': round(100 * units / n, 1),
      'avg_edge': round(sum(r['edge'] for r in rows) / n, 1),
      'cum': cum, 'by_month': by_month,
  }


def _recommended_bets_history(resolved, sport, bet_type='moneyline'):
  """How the ★ recommendations have held up for a given market. Replays the
  star rule (_best_market_pick/_edge_star.html) over resolved games using the
  odds and model probability stored at prediction time: the picked side is
  recommended when the model gives it a >=4pt edge over the vig-free price,
  Kelly is positive and the payout is at least 0.25 to 1. Flat 1u stakes at
  the stored American price. Spread/total are only evaluated for sports with
  a validated model in that market (mirrors _best_market_pick's restriction),
  same as the live ★ — elsewhere this returns None so the card hides itself."""
  if bet_type == 'spread' and sport not in spread_model.VALIDATED_SPORTS:
    return None
  extractor = _RB_EXTRACTORS.get(bet_type, _rb_extract_ml)

  rows = []
  for p in resolved:
    ext = extractor(p, sport)
    if ext is None:
      continue
    prob, mkt, amer, won, pick, opp = ext
    b = (amer / 100.0) if amer > 0 else (-100.0 / amer)
    edge = (prob - mkt) * 100
    kelly = (b * prob - (1 - prob)) / b
    if not (kelly > 0 and edge >= 4 and b >= 0.25):
      continue
    if bet_type == 'spread' and sport in spread_model.VALIDATED_SPORTS:
      sts = _spread_omen_score(sport, p.factors_json, p.spread_pick_line,
                                 p.spread_home_price, p.spread_away_price)
      if sts < _SPREAD_OMEN_FLOOR:
        continue
    if bet_type == 'moneyline' and sport == 'NHL' and not _nhl_ml_gate_passes(edge, amer):
      continue
    if bet_type == 'moneyline' and sport == 'NBA' and not _nba_ml_gate_passes(amer):
      continue
    if bet_type == 'spread' and sport == 'NHL' and not _nhl_spread_gate_passes(amer):
      continue
    rows.append({
        'date': p.game_date,
        'pick': pick,
        'opp': opp,
        'amer': amer,
        'edge': round(edge, 1),
        'won': won,
        'profit': round(b if won else -1.0, 3),
    })
  if not rows:
    return None
  rows.sort(key=lambda r: r['date'])
  # Baseline: how the same market's model-favored side did when NOT recommended.
  base_n = base_w = 0
  rec_keys = {(r['date'], r['pick']) for r in rows}
  for p in resolved:
    ext = extractor(p, sport)
    if ext is None:
      continue
    _, _, _, won, pick, _ = ext
    if (p.game_date, pick) in rec_keys:
      continue
    base_n += 1
    base_w += 1 if won else 0

  all_time = _rb_stats_block(rows)
  since_fix_rows = [r for r in rows if r['date'] >= _CALIBRATION_FIX_DATE]
  since_fix = _rb_stats_block(since_fix_rows) if since_fix_rows else None

  return {
      **all_time,
      'baseline_n': base_n,
      'baseline_wr': round(100 * base_w / base_n, 1) if base_n else None,
      'recent': list(reversed(rows[-15:])),
      'calibration_fix_date': _CALIBRATION_FIX_DATE,
      'since_fix': since_fix,
  }


def _pip_bucket_stats(rows, prob_attr, outcome_attr, roi_attr):
  """Break down win rate / ROI by the 1-6 confidence pip scale shown on the
  game card chips (_market_chips.html mc_*_conf_pips), so 'is a 5-pip
  Moneyline pick actually beating a 2-pip one' can be answered directly in
  the same units the user sees on the card."""
  buckets = {i: {'wins': 0, 'total': 0, 'roi': []} for i in range(1, 7)}
  for p in rows:
    outcome = getattr(p, outcome_attr)
    if outcome is None:
      continue
    prob = getattr(p, prob_attr)
    if prob is None:
      continue
    conf = max(prob, 1 - prob) * 100
    if   conf >= 75: pip = 6
    elif conf >= 68: pip = 5
    elif conf >= 62: pip = 4
    elif conf >= 58: pip = 3
    elif conf >= 54: pip = 2
    else:            pip = 1
    correct = (prob >= 0.5) == bool(outcome)
    bkt = buckets[pip]
    bkt['total'] += 1
    if correct:
      bkt['wins'] += 1
    r = getattr(p, roi_attr)
    if r is not None:
      bkt['roi'].append(r)

  stats = []
  for pip in range(1, 7):
    bkt = buckets[pip]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    stats.append({
        'pips':     pip,
        'count':    bkt['total'],
        'win_rate': round(bkt['wins'] / bkt['total'] * 100, 1),
        'avg_roi':  round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None,
    })
  return stats


def _bet_type_accuracy_stats(resolved, prob_attr, outcome_attr, roi_attr):
  """Accuracy/Brier/log-loss/calibration engine for a non-moneyline bet type
  (Spread or Total), mirroring the moneyline computation below but generic
  over which GamePrediction attributes hold the probability/outcome/ROI.
  `outcome_attr` is a literal boolean outcome (e.g. spread_covered = did home
  cover), symmetric with home_won — pushes/unresolved rows (outcome is None)
  are excluded up front so Brier/log-loss only sees decided picks."""
  rows = [p for p in resolved if getattr(p, outcome_attr) is not None]
  n = len(rows)
  stats = {'n': n, 'wins': 0, 'losses': 0, 'accuracy': None, 'brier': None,
           'log_loss': None, 'roi': None, 'buckets': []}
  if not n:
    return stats

  b_sum = ll_sum = correct = 0.0
  roi_vals = []
  for p in rows:
    outcome = 1.0 if getattr(p, outcome_attr) else 0.0
    prob    = max(0.001, min(0.999, getattr(p, prob_attr) or 0.5))
    b_sum  += (prob - outcome) ** 2
    ll_sum += outcome * math.log(prob) + (1 - outcome) * math.log(1 - prob)
    if (prob >= 0.5) == bool(getattr(p, outcome_attr)):
      correct += 1
    r = getattr(p, roi_attr)
    if r is not None:
      roi_vals.append(r)

  stats['brier']    = round(b_sum / n, 4)
  stats['log_loss'] = round(-ll_sum / n, 4)
  stats['accuracy'] = round(correct / n * 100, 1)
  stats['wins']      = int(correct)
  stats['losses']    = n - int(correct)
  stats['roi']       = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None

  # Calibration: bucket by confidence in whichever side the model picked
  # (mirrors the moneyline "favored team" framing).
  buckets = []
  for lo, hi in [(50, 52), (52, 54), (54, 56), (56, 58), (58, 60), (60, 65), (65, 70), (70, 75)]:
    mid = (lo + hi) / 200.0
    bucket_games = []
    for p in rows:
      raw_prob  = getattr(p, prob_attr) or 0.5
      pick_prob = raw_prob if raw_prob >= 0.5 else 1.0 - raw_prob
      if lo / 100 <= pick_prob < hi / 100:
        pick_correct = (raw_prob >= 0.5) == bool(getattr(p, outcome_attr))
        r = getattr(p, roi_attr)
        bucket_games.append({'won': pick_correct, 'roi': r})
    cnt = len(bucket_games)
    if cnt == 0:
      continue
    wins_b   = sum(1 for g in bucket_games if g['won'])
    roi_vals_b = [g['roi'] for g in bucket_games if g['roi'] is not None]
    actual = wins_b / cnt
    buckets.append({
        'label':   f'{lo}–{hi}%',
        'mid':     round(mid * 100, 1),
        'count':   cnt,
        'wins':    wins_b,
        'actual':  round(actual * 100, 1),
        'error':   round((actual - mid) * 100, 1),
        'avg_roi': round(sum(roi_vals_b) / len(roi_vals_b) * 100, 1) if roi_vals_b else None,
    })
  stats['buckets'] = buckets
  stats['pip_buckets'] = _pip_bucket_stats(rows, prob_attr, outcome_attr, roi_attr)
  return stats


def _paper_record(sport, market='ml', snap='t60'):
  """Compact paper-ledger summary for a sport, for cards outside the Model
  page: recommended picks, or every game for tracking-only sports (which
  never recommend). None when nothing has been logged yet."""
  q = PaperPick.query.filter_by(sport=sport, market=market, snapshot=snap)
  tracking_only = sport in _TRACKING_ONLY_SPORTS
  if not tracking_only:
    q = q.filter(PaperPick.recommended.is_(True))
  rows = [{'result': r.result, 'profit': r.profit, 'edge': r.edge or 0.0,
           'clv_prob': r.clv_prob, 'clv_pts': r.clv_pts} for r in q.all()]
  if not rows:
    return None
  return {**paper_ledger.summarize(rows),
          'pool_label': 'Every game' if tracking_only else 'Recommended picks'}


def _paper_ledger_context(sport, bet_type, snap, pool):
  """Paper-ledger block for the Model page: record/ROI/CLV for every logged
  side vs the recommended subset, plus a shadow bankroll for the chosen pool.
  Same selection, filtered only by market and snapshot, so the gap between
  the two summaries is what the recommendation filter adds or costs."""
  market = {'spread': 'spread', 'total': 'total'}.get(bet_type, 'ml')
  snap = 't60' if market == 'total' else (snap if snap in paper_ledger.SNAPSHOTS else 't60')
  pool = 'all' if market == 'total' else (pool if pool in ('rec', 'all') else 'rec')
  q = PaperPick.query.filter_by(sport=sport, market=market, snapshot=snap)
  rows = [{
      'id': r.id, 'date': r.game_date, 'start': r.game_time_utc or r.game_date,
      'label': r.label, 'odds': r.odds, 'edge': r.edge or 0.0, 'kelly': r.kelly,
      'recommended': bool(r.recommended), 'result': r.result, 'profit': r.profit,
      'clv_prob': r.clv_prob, 'clv_pts': r.clv_pts,
  } for r in q.all()]
  rec_rows = [r for r in rows if r['recommended']]
  pool_rows = rec_rows if pool == 'rec' else rows
  settings = Setting.query.first()
  return {
      'market': market, 'snap': snap, 'pool': pool,
      'all': paper_ledger.summarize(rows),
      'rec': paper_ledger.summarize(rec_rows),
      'tracking_only': sport in _TRACKING_ONLY_SPORTS or market == 'total',
      'shadow': paper_ledger.shadow_bankroll(
          pool_rows, kelly_cap=(settings.percent_bankroll if settings and settings.percent_bankroll else 0.25)),
  }


def _market_home_prob(p):
  """DraftKings' vig-free home win chance at prediction time, or None."""
  try:
    h, a = int(p.home_odds), int(p.away_odds)
  except (TypeError, ValueError):
    return None
  imp = lambda o: 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)
  rh, ra = imp(h), imp(a)
  return rh / (rh + ra) if rh + ra else None


def _vs_market(resolved):
  """The model's moneyline read against DraftKings' on the same games.

  Brier and hit rate for both, plus the games where they disagree on the
  favorite, the only games where the model's opinion changes a bet."""
  n = m_b = k_b = m_right = k_right = 0
  dis = {'n': 0, 'wins': 0, 'roi': []}
  for p in resolved:
    mk = _market_home_prob(p)
    if mk is None or p.home_prob is None:
      continue
    o = 1.0 if p.home_won else 0.0
    n += 1
    m_b += (p.home_prob - o) ** 2
    k_b += (mk - o) ** 2
    m_right += (p.home_prob >= 0.5) == bool(p.home_won)
    k_right += (mk >= 0.5) == bool(p.home_won)
    if (p.home_prob >= 0.5) != (mk >= 0.5):
      won = (p.home_prob >= 0.5) == bool(p.home_won)
      dis['n'] += 1
      dis['wins'] += won
      odds = p.home_odds if p.home_prob >= 0.5 else p.away_odds
      dis['roi'].append((odds / 100.0 if odds > 0 else 100.0 / -odds) if won else -1.0)
  if not n:
    return None
  return {
      'n': n,
      'model_brier': round(m_b / n, 4), 'market_brier': round(k_b / n, 4),
      'model_acc': round(m_right / n * 100, 1), 'market_acc': round(k_right / n * 100, 1),
      'dis_n': dis['n'], 'dis_wins': dis['wins'],
      'dis_roi': round(sum(dis['roi']) / len(dis['roi']) * 100, 1) if dis['roi'] else None,
  }


def _model_scorecard():
  """One row per sport for the Film Room's cross-sport strip: graded games,
  hit rate, Brier against DraftKings and the last 30 days. Shared across
  workers for 10 minutes; it scans every resolved prediction."""
  import shared_cache
  cached = shared_cache.get('model_scorecard', 600)
  if cached is not None:
    return cached
  cutoff = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
  by_sport = {}
  for p in GamePrediction.query.filter(GamePrediction.home_won.isnot(None)).all():
    by_sport.setdefault(p.sport, []).append(p)
  rows = []
  for sport in _MODEL_SPORTS:
    res = by_sport.get(sport) or []
    if not res:
      continue
    right = sum((((p.home_prob or 0.5) >= 0.5) == bool(p.home_won)) for p in res)
    recent = [p for p in res if p.game_date >= cutoff]
    r_right = sum((((p.home_prob or 0.5) >= 0.5) == bool(p.home_won)) for p in recent)
    vm = _vs_market(res)
    rows.append({
        'sport': sport, 'n': len(res),
        'acc': round(right / len(res) * 100, 1),
        'recent_n': len(recent),
        'recent_acc': round(r_right / len(recent) * 100, 1) if recent else None,
        'model_brier': vm and vm['model_brier'], 'market_brier': vm and vm['market_brier'],
        'tracking_only': sport in _TRACKING_ONLY_SPORTS,
    })
  shared_cache.put('model_scorecard', rows)
  return rows


@app.route('/model')
def model_performance():
  from collections import defaultdict as _dd

  sport = request.args.get('sport', 'MLB').upper()
  if sport not in _MODEL_SPORTS:
    sport = 'MLB'

  bet_type = request.args.get('type', 'moneyline').lower()
  if bet_type not in ('moneyline', 'spread', 'total'):
    bet_type = 'moneyline'

  preds = (GamePrediction.query
           .filter_by(sport=sport)
           .order_by(GamePrediction.game_date.desc(), GamePrediction.id.desc())
           .all())

  resolved = [p for p in preds if p.home_won is not None]
  n = len(resolved)

  # The non-moneyline tab's stats block (template calls it spread_stats).
  # Totals are tracking-only: graded on the model's over/under side.
  if bet_type == 'total':
    spread_stats = _bet_type_accuracy_stats(resolved, 'total_over_prob', 'total_went_over', 'total_pick_roi')
  else:
    spread_stats = _bet_type_accuracy_stats(resolved, 'spread_cover_prob', 'spread_covered', 'spread_pick_roi')

  brier = accuracy = log_loss_val = None
  if n:
    b_sum = ll_sum = correct = 0.0
    for p in resolved:
      outcome = 1.0 if p.home_won else 0.0
      prob    = max(0.001, min(0.999, p.home_prob or 0.5))
      b_sum  += (prob - outcome) ** 2
      ll_sum += outcome * math.log(prob) + (1 - outcome) * math.log(1 - prob)
      if (prob >= 0.5) == p.home_won:
        correct += 1
    brier        = round(b_sum / n, 4)
    log_loss_val = round(-ll_sum / n, 4)
    accuracy     = round(correct / n * 100, 1)

  # Calibration: bucket by favored-team probability, check if favored team won.
  # home_prob >= 0.5  → home team is favored; favored_prob = home_prob
  # home_prob <  0.5  → away team is favored; favored_prob = 1 - home_prob
  buckets = []
  for lo, hi in [(50, 52), (52, 54), (54, 56), (56, 58), (58, 60), (60, 65), (65, 70), (70, 75)]:
    mid = (lo + hi) / 200.0
    bucket_games = []
    for p in resolved:
      hp = p.home_prob or 0.5
      fav_prob = hp if hp >= 0.5 else 1.0 - hp
      if lo / 100 <= fav_prob < hi / 100:
        fav_home = hp >= 0.5
        fav_won  = fav_home == bool(p.home_won)
        pick_odds = p.home_odds if fav_home else p.away_odds
        roi = None
        if pick_odds and p.home_odds and p.away_odds:
          try:
            o = int(pick_odds)
            profit = o / 100.0 if o > 0 else 100.0 / (-o)
            roi = profit if fav_won else -1.0
          except (TypeError, ValueError):
            pass
        bucket_games.append({'won': fav_won, 'roi': roi})
    cnt  = len(bucket_games)
    wins = sum(1 for g in bucket_games if g['won'])
    roi_vals = [g['roi'] for g in bucket_games if g['roi'] is not None]
    actual = wins / cnt if cnt else None
    if cnt == 0:
      continue
    buckets.append({
        'label':   f'{lo}–{hi}%',
        'mid':     round(mid * 100, 1),
        'count':   cnt,
        'wins':    wins,
        'actual':  round(actual * 100, 1) if actual is not None else None,
        'error':   round((actual - mid) * 100, 1) if actual is not None else None,
        'avg_roi': round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None,
    })

  ml_pip_stats = _pip_bucket_stats(resolved, 'home_prob', 'home_won', 'pick_roi')

  _team_prefix = re.compile(r'^(?:[A-Z]{2,4}|Hm|Aw) ')
  factor_data = _dd(list)
  for p in resolved:
    outcome = 1.0 if p.home_won else 0.0
    try:
      for label, contrib in (json.loads(p.factors_json or '[]') or []):
        norm_label = _team_prefix.sub('', label)
        factor_data[norm_label].append((float(contrib), outcome))
    except Exception:
      pass

  factor_stats = []
  for label, pts in factor_data.items():
    if len(pts) < 5:
      continue
    contribs = [c for c, _ in pts]
    outcomes = [o for _, o in pts]
    nc       = len(pts)
    # Skip factors that are effectively a fixed constant (e.g. Home Field is
    # hardcoded to 0.11 every game) — a single stray historical value from
    # before some past recalibration is enough to make naive variance nonzero,
    # producing a "correlation" that's really just whether that one outlier
    # game's home team happened to win. Require real spread, not just any spread.
    most_common_frac = max(Counter(contribs).values()) / nc
    if most_common_frac >= 0.95:
      continue  # >=95% identical — not a real distribution, skip
    mc, mo   = sum(contribs) / nc, sum(outcomes) / nc
    dc       = sum((c - mc) ** 2 for c in contribs) ** 0.5
    if dc < 1e-9:
      continue  # factor always contributes 0 — no longer in model, skip
    do       = sum((o - mo) ** 2 for o in outcomes) ** 0.5
    num      = sum((c - mc) * (o - mo) for c, o in pts)
    corr     = (num / (dc * do)) if do > 0 else 0.0
    factor_stats.append({
        'label': label,
        'corr':  round(corr, 3),
        'avg':   round(mc, 3),
        'n':     nc,
    })
  factor_stats.sort(key=lambda x: abs(x['corr']), reverse=True)

  # Baseline: win rate + ROI across all resolved picks with odds (denominator for lift)
  _base_wins = _base_total = 0
  _base_roi = []
  for p in resolved:
    if not p.home_odds or not p.away_odds:
      continue
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    _base_total += 1
    if model_won:
      _base_wins += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        _base_roi.append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass
  baseline_wr  = (_base_wins / _base_total * 100) if _base_total else None
  baseline_roi = (sum(_base_roi) / len(_base_roi) * 100) if _base_roi else None

  # Rank performance: does pick #1 outperform #2, #3 etc.?
  rank_buckets = {}  # label -> {'won', 'roi', 'clv', 'total'}
  for p in resolved:
    r = p.daily_rank
    if r is None or not p.home_odds or not p.away_odds:
      continue
    if r <= 3:
      lbl = str(r)         # show #1, #2, #3 individually
    elif r <= 5:
      lbl = '4–5'
    else:
      lbl = '6+'
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    pick_odds = p.home_odds if fav_home else p.away_odds
    roi = None
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        roi = round(profit if model_won else -1.0, 4)
      except (TypeError, ValueError):
        pass
    clv = p.pick_clv
    if clv is None and p.closing_home_odds and p.closing_away_odds:
      vf_open_h, vf_open_a   = _vig_free_implied(p.home_odds, p.away_odds)
      vf_close_h, vf_close_a = _vig_free_implied(p.closing_home_odds, p.closing_away_odds)
      if vf_open_h and vf_close_h:
        open_pick  = vf_open_h  if fav_home else vf_open_a
        close_pick = vf_close_h if fav_home else vf_close_a
        clv = round((close_pick - open_pick) * 100, 2)
    if lbl not in rank_buckets:
      rank_buckets[lbl] = {'wins': 0, 'total': 0, 'roi': [], 'clv': []}
    rank_buckets[lbl]['total'] += 1
    if model_won:
      rank_buckets[lbl]['wins'] += 1
    if roi is not None:
      rank_buckets[lbl]['roi'].append(roi)
    if clv is not None:
      rank_buckets[lbl]['clv'].append(clv)

  rank_stats = []
  for lbl in ['1', '2', '3', '4–5', '6+']:
    b = rank_buckets.get(lbl)
    if not b or b['total'] == 0:
      continue
    roi_vals = b['roi']
    clv_vals = b['clv']
    wr  = round(b['wins'] / b['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    rank_stats.append({
        'rank':     f'#{lbl}',
        'count':    b['total'],
        'win_rate': wr,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
        'lift_roi': round(avg_roi - baseline_roi, 1) if (avg_roi is not None and baseline_roi is not None) else None,
        'avg_roi':  avg_roi,
        'avg_clv':  round(sum(clv_vals) / len(clv_vals), 2) if clv_vals else None,
        'clv_n':    len(clv_vals),
    })

  # ── Primary score buckets (Omen, or Phantom for _PHANTOM_SPORTS) ───────────
  _score_order = ['70+', '55–70', '42–55', '28–42', '< 28']
  _score_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _score_order}
  for p in resolved:
    if not p.home_odds or not p.away_odds:
      continue
    _omen_detail_sb = _omen_score(p.home_prob, p.home_odds, p.away_odds, p.factors_json, sport=sport, detail=True)
    _lm_sb = _line_move_pct(p.home_prob, p.closing_home_odds or p.home_odds,
                             p.closing_away_odds or p.away_odds,
                             p.opening_home_odds, p.opening_away_odds)
    ts, _ = _primary_score(_omen_detail_sb, sport, line_move_pct=_lm_sb, clv_pct=p.pick_clv)
    if ts == 0:
      continue
    if   ts >= 70: slbl = '70+'
    elif ts >= 55: slbl = '55–70'
    elif ts >= 42: slbl = '42–55'
    elif ts >= 28: slbl = '28–42'
    else:          slbl = '< 28'
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    pick_odds = p.home_odds if fav_home else p.away_odds
    roi = None
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        roi = profit if model_won else -1.0
      except (TypeError, ValueError):
        pass
    bkt = _score_bkts[slbl]
    bkt['total'] += 1
    if model_won:
      bkt['wins'] += 1
    if roi is not None:
      bkt['roi'].append(roi)

  score_bucket_stats = []
  for lbl in _score_order:
    bkt = _score_bkts[lbl]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    score_bucket_stats.append({
        'label':    lbl,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
        'lift_roi': round(avg_roi - baseline_roi, 1) if (avg_roi is not None and baseline_roi is not None) else None,
    })

  # ── Spread Omen Score buckets (diagnostic: does the score separate ROI?) ───
  # Only computed for the Spread tab on a spread_model.VALIDATED_SPORTS sport
  # (MLB) — see _spread_omen_score's docstring for why. Intentionally no
  # lift_wr/lift_roi columns here: baseline_wr/baseline_roi above are the
  # moneyline baseline and aren't a meaningful comparison for spread picks.
  spread_omen_bucket_stats = []
  if bet_type == 'spread' and sport in spread_model.VALIDATED_SPORTS:
    _sts_order = ['70+', '55–70', '42–55', '28–42', '< 28']
    _sts_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _sts_order}
    for p in resolved:
      if p.spread_covered is None:
        continue
      ext = _spread_pick_vars(sport, p.factors_json, p.spread_pick_line,
                               p.spread_home_price, p.spread_away_price)
      if ext is None:
        continue
      favors_home, _pick_prob, _mkt_implied, amer_odds, _wf_rows = ext
      sts = _spread_omen_score(sport, p.factors_json, p.spread_pick_line,
                                 p.spread_home_price, p.spread_away_price)
      if sts == 0:
        continue
      if   sts >= 70: slbl = '70+'
      elif sts >= 55: slbl = '55–70'
      elif sts >= 42: slbl = '42–55'
      elif sts >= 28: slbl = '28–42'
      else:           slbl = '< 28'
      won = bool(p.spread_covered) == favors_home
      try:
        o = int(amer_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
      except (TypeError, ValueError):
        continue
      bkt = _sts_bkts[slbl]
      bkt['total'] += 1
      if won:
        bkt['wins'] += 1
      bkt['roi'].append(profit if won else -1.0)

    for lbl in _sts_order:
      bkt = _sts_bkts[lbl]
      if bkt['total'] == 0:
        continue
      roi_vals = bkt['roi']
      spread_omen_bucket_stats.append({
          'label':    lbl,
          'count':    bkt['total'],
          'win_rate': round(bkt['wins'] / bkt['total'] * 100, 1),
          'avg_roi':  round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None,
      })

  # ── Market agreement (model vs opening market) ──────────────────────────────
  _mkt_order = ['< -6%', '-6 to -2%', '-2 to +5%', '+5 to +10%', '> +10%']
  _mkt_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _mkt_order}
  for p in resolved:
    if not p.home_prob or not p.home_odds or not p.away_odds:
      continue
    vf_h, vf_a = _vig_free_implied(p.home_odds, p.away_odds)
    if vf_h is None:
      continue
    fav_home  = (p.home_prob or 0.5) >= 0.5
    pick_prob = p.home_prob if fav_home else 1.0 - p.home_prob
    mkt_prob  = vf_h if fav_home else vf_a
    diff = (pick_prob - mkt_prob) * 100
    if diff < -6:    mlbl = '< -6%'
    elif diff < -2:  mlbl = '-6 to -2%'
    elif diff <= 5:  mlbl = '-2 to +5%'
    elif diff <= 10: mlbl = '+5 to +10%'
    else:            mlbl = '> +10%'
    bkt = _mkt_bkts[mlbl]
    bkt['total'] += 1
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    if model_won:
      bkt['wins'] += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        bkt['roi'].append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass

  market_agree_stats = []
  for lbl in _mkt_order:
    bkt = _mkt_bkts[lbl]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    market_agree_stats.append({
        'label':    lbl,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
    })

  # ── Factor consensus (fraction of significant factors aligning with pick) ───
  _cons_order = ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%']
  _cons_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _cons_order}
  for p in resolved:
    if not p.home_odds or not p.away_odds:
      continue
    try:
      factors = json.loads(p.factors_json or '[]')
    except Exception:
      continue
    sig = [(l, c) for l, c in (factors or []) if abs(c) > 0.03]
    if not sig:
      continue
    fav_home = (p.home_prob or 0.5) >= 0.5
    total_w  = sum(abs(c) for _, c in sig)
    align_w  = sum(abs(c) for _, c in sig if (c > 0) == fav_home)
    ratio    = align_w / total_w if total_w > 0 else 0.5
    if ratio < 0.20:   clbl = '0–20%'
    elif ratio < 0.40: clbl = '20–40%'
    elif ratio < 0.60: clbl = '40–60%'
    elif ratio < 0.80: clbl = '60–80%'
    else:              clbl = '80–100%'
    bkt = _cons_bkts[clbl]
    bkt['total'] += 1
    model_won = fav_home == bool(p.home_won)
    if model_won:
      bkt['wins'] += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        bkt['roi'].append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass

  consensus_stats = []
  for lbl in _cons_order:
    bkt = _cons_bkts[lbl]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    consensus_stats.append({
        'label':    lbl,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
    })

  # ── Favorite vs Underdog ────────────────────────────────────────────────────
  _fv_keys = ['Fav', 'Dog']
  _fv_bkts = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _fv_keys}
  for p in resolved:
    if not p.home_odds or not p.away_odds:
      continue
    vf_h, vf_a = _vig_free_implied(p.home_odds, p.away_odds)
    if vf_h is None:
      continue
    fav_home  = (p.home_prob or 0.5) >= 0.5
    mkt_prob  = vf_h if fav_home else vf_a
    fv_key    = 'Fav' if mkt_prob >= 0.5 else 'Dog'
    model_won = fav_home == bool(p.home_won)
    pick_odds = p.home_odds if fav_home else p.away_odds
    roi = None
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        roi = profit if model_won else -1.0
      except (TypeError, ValueError):
        pass
    bkt = _fv_bkts[fv_key]
    bkt['total'] += 1
    if model_won:
      bkt['wins'] += 1
    if roi is not None:
      bkt['roi'].append(roi)

  fav_dog_stats = []
  for fv in _fv_keys:
    bkt = _fv_bkts[fv]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    fav_dog_stats.append({
        'type':     fv,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
        'by_grade': [],
    })

  # ── Situational splits: day of week, travel distance ────────────────────────
  # Exploratory only — these are NOT fed into _best_market_pick or any score
  # formula. Thin/uneven samples here are expected; see "only surface
  # validated/consistent-edge picks" — this section is for research, not recs.
  _dow_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
  _dow_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _dow_order}
  for p in resolved:
    if not p.home_odds or not p.away_odds:
      continue
    try:
      wd = datetime.strptime(p.game_date, '%Y-%m-%d').weekday()
    except (TypeError, ValueError):
      continue
    dlbl = _dow_order[wd]
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    pick_odds = p.home_odds if fav_home else p.away_odds
    bkt = _dow_bkts[dlbl]
    bkt['total'] += 1
    if model_won:
      bkt['wins'] += 1
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        bkt['roi'].append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass

  dow_stats = []
  for lbl in _dow_order:
    bkt = _dow_bkts[lbl]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    dow_stats.append({
        'label':    lbl,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
        'lift_roi': round(avg_roi - baseline_roi, 1) if (avg_roi is not None and baseline_roi is not None) else None,
    })

  # Travel distance only computable for sports team_venues.py covers today
  # (NFL, MLB) — needs a stadium lat/lon table, not just a rest/odds read.
  _venue_sport = {'NFL': 'nfl', 'MLB': 'mlb'}.get(sport)
  _travel_order = ['Regional (<300mi)', '300–1000mi', '1000–2000mi', '2000mi+']
  travel_stats = []
  if _venue_sport:
    def _travel_bucket(miles):
      if miles < 300:  return _travel_order[0]
      if miles < 1000: return _travel_order[1]
      if miles < 2000: return _travel_order[2]
      return _travel_order[3]

    _tv_bkts = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _travel_order}
    for p in resolved:
      if not p.home_odds or not p.away_odds:
        continue
      away_abbr = team_venues.abbr_from_name(p.away_team, _venue_sport)
      home_abbr = team_venues.abbr_from_name(p.home_team, _venue_sport)
      if not away_abbr or not home_abbr:
        continue
      miles = team_venues.travel_miles(away_abbr, home_abbr, _venue_sport)
      if miles is None:
        continue
      tlbl = _travel_bucket(miles)
      fav_home  = (p.home_prob or 0.5) >= 0.5
      model_won = fav_home == bool(p.home_won)
      pick_odds = p.home_odds if fav_home else p.away_odds
      bkt = _tv_bkts[tlbl]
      bkt['total'] += 1
      if model_won:
        bkt['wins'] += 1
      if pick_odds:
        try:
          o = int(pick_odds)
          profit = o / 100.0 if o > 0 else 100.0 / (-o)
          bkt['roi'].append(profit if model_won else -1.0)
        except (TypeError, ValueError):
          pass

    for lbl in _travel_order:
      bkt = _tv_bkts[lbl]
      if bkt['total'] == 0:
        continue
      roi_vals = bkt['roi']
      wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
      avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
      travel_stats.append({
          'label':    lbl,
          'count':    bkt['total'],
          'win_rate': wr,
          'avg_roi':  avg_roi,
          'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
          'lift_roi': round(avg_roi - baseline_roi, 1) if (avg_roi is not None and baseline_roi is not None) else None,
      })

  # Trend over time — weekly (Mon-start) win rate + Brier, for a time-axis
  # chart. Exploratory zone, same caveat as above: no sample-size floor here,
  # a 2-game week renders same as a 20-game week — the chart tooltip shows n.
  _trend_bkts = {}  # week_start (date str) -> {'wins','total','brier_sum','roi':[]}
  for p in resolved:
    try:
      gd = datetime.strptime(p.game_date, '%Y-%m-%d')
    except (TypeError, ValueError):
      continue
    week_start = (gd - timedelta(days=gd.weekday())).strftime('%Y-%m-%d')
    b = _trend_bkts.setdefault(week_start, {'wins': 0, 'total': 0, 'brier_sum': 0.0, 'roi': [], 'mkt': []})
    prob = max(0.001, min(0.999, p.home_prob or 0.5))
    outcome = 1.0 if p.home_won else 0.0
    _mk = _market_home_prob(p)
    if _mk is not None:
      b['mkt'].append((prob - outcome) ** 2 - (_mk - outcome) ** 2)
    b['brier_sum'] += (prob - outcome) ** 2
    b['total'] += 1
    fav_home  = prob >= 0.5
    model_won = fav_home == bool(p.home_won)
    if model_won:
      b['wins'] += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    if pick_odds and p.home_odds and p.away_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        b['roi'].append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass

  trend_weeks = []
  for week_start in sorted(_trend_bkts.keys()):
    b = _trend_bkts[week_start]
    roi_vals = b['roi']
    try:
      _wk_dt = datetime.strptime(week_start, '%Y-%m-%d')
      _wk_label = f"{_wk_dt.month}/{_wk_dt.day}"
    except ValueError:
      _wk_label = week_start
    trend_weeks.append({
        'week':     week_start,
        'label':    _wk_label,
        'count':    b['total'],
        'win_rate': round(b['wins'] / b['total'] * 100, 1) if b['total'] else None,
        'brier':    round(b['brier_sum'] / b['total'], 4) if b['total'] else None,
        'avg_roi':  round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None,
        # Model Brier minus DraftKings' on the same games; below 0 = sharper.
        'vs_mkt':   round(sum(b['mkt']) / len(b['mkt']), 4) if b['mkt'] else None,
    })

  # ── Closing line distance (model vs closing market) ─────────────────────────
  _cld_order = ['< -5%', '-5 to 0%', '0 to +5%', '> +5%']
  _cld_bkts  = {k: {'wins': 0, 'total': 0, 'roi': []} for k in _cld_order}
  for p in resolved:
    if not p.home_prob or not p.home_odds or not p.away_odds:
      continue
    if not p.closing_home_odds or not p.closing_away_odds:
      continue
    vf_ch, vf_ca = _vig_free_implied(p.closing_home_odds, p.closing_away_odds)
    if vf_ch is None:
      continue
    fav_home   = (p.home_prob or 0.5) >= 0.5
    pick_prob  = p.home_prob if fav_home else 1.0 - p.home_prob
    close_prob = vf_ch if fav_home else vf_ca
    diff = (pick_prob - close_prob) * 100
    if diff < -5:   cdlbl = '< -5%'
    elif diff < 0:  cdlbl = '-5 to 0%'
    elif diff <= 5: cdlbl = '0 to +5%'
    else:           cdlbl = '> +5%'
    bkt = _cld_bkts[cdlbl]
    bkt['total'] += 1
    model_won = fav_home == bool(p.home_won)
    if model_won:
      bkt['wins'] += 1
    pick_odds = p.home_odds if fav_home else p.away_odds
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        bkt['roi'].append(profit if model_won else -1.0)
      except (TypeError, ValueError):
        pass

  closing_dist_stats = []
  for lbl in _cld_order:
    bkt = _cld_bkts[lbl]
    if bkt['total'] == 0:
      continue
    roi_vals = bkt['roi']
    wr  = round(bkt['wins'] / bkt['total'] * 100, 1)
    avg_roi = round(sum(roi_vals) / len(roi_vals) * 100, 1) if roi_vals else None
    closing_dist_stats.append({
        'label':    lbl,
        'count':    bkt['total'],
        'win_rate': wr,
        'avg_roi':  avg_roi,
        'lift_wr':  round(wr - baseline_wr, 1) if baseline_wr is not None else None,
    })

  # ── Rank comparison: Omen Score vs Phantom Score ────────────────────────────
  # Use all resolved games with odds + pick_roi. For the market signal we use:
  #   line_move: opening_home_odds → closing_home_odds (preferred going forward)
  #   pick_clv:  entry → close fallback for games without opening_home_odds stored
  # The Phantom formula requires at least one market signal; retroactive Omen
  # Score runs on all games with odds. Sharp Score was retired 2026-10-20 — it
  # never beat either formula in any sport's backtest, so it's gone rather
  # than carried as dead weight in this comparison.
  from itertools import groupby as _igroupby
  _ranked = [p for p in resolved if p.pick_roi is not None and p.home_odds and p.away_odds]

  # Compute per-game retroactive Omen Score and market signal
  _retro_ts_map  = {}   # {id: retro_ts_rank}
  _phantom_rank_map = {}   # {id: phantom_rank}

  for _dt, _grp in _igroupby(
      sorted(_ranked, key=lambda x: x.game_date), key=lambda x: x.game_date
  ):
    _day = list(_grp)

    # Retroactive Omen Score rank (current formula, no stale daily_rank)
    _ts_scored = []
    for _g in _day:
      _td = _omen_score(_g.home_prob, _g.home_odds, _g.away_odds, _g.factors_json, sport=sport, detail=True)
      _ts_scored.append((_g.id, _td.get('score', 0), _td))
    _ts_scored.sort(key=lambda x: -x[1])
    for _r, (_gid, _, __) in enumerate(_ts_scored, 1):
      _retro_ts_map[_gid] = _r

    # Phantom rank: requires at least one market signal
    _phantom_scored = []
    for _g in _day:
      _td = next((t for gid, _, t in _ts_scored if gid == _g.id), {})
      lm = _line_move_pct(_g.home_prob, _g.closing_home_odds or _g.home_odds,
                          _g.closing_away_odds or _g.away_odds,
                          _g.opening_home_odds, _g.opening_away_odds)
      sc = _phantom_score(_td, clv_pct=_g.pick_clv, line_move_pct=lm)
      if sc > 0:
        _phantom_scored.append((_g.id, sc))
    _phantom_scored.sort(key=lambda x: -x[1])
    for _r, (_gid, _) in enumerate(_phantom_scored, 1):
      _phantom_rank_map[_gid] = _r

  # Games eligible for each system
  _ts_eligible      = _ranked                                            # all with odds
  _phantom_eligible = [g for g in _ranked if _phantom_rank_map.get(g.id)]  # need signal

  _RANK_BUCKETS_DEF = [('#1', 1, 1), ('#2-3', 2, 3), ('#4-6', 4, 6), ('#7+', 7, 999)]

  def _rank_bucket_stats(games, rank_fn):
    rows = []
    for label, lo, hi in _RANK_BUCKETS_DEF:
      bkt = [g for g in games if rank_fn(g) is not None and lo <= rank_fn(g) <= hi]
      if not bkt:
        rows.append({'label': label, 'n': 0, 'wr': None, 'roi': None})
        continue
      _fh = {g.id: (g.home_prob or 0.5) >= 0.5 for g in bkt}
      wins = sum(1 for g in bkt if (_fh[g.id] == bool(g.home_won)))
      roi_vals = [g.pick_roi for g in bkt if g.pick_roi is not None]
      rows.append({
        'label': label,
        'n':     len(bkt),
        'wr':    round(100 * wins / len(bkt), 1),
        'roi':   round(100 * sum(roi_vals) / len(roi_vals), 1) if roi_vals else None,
      })
    return rows

  rank_cmp_ts      = _rank_bucket_stats(_ts_eligible,      lambda g: _retro_ts_map.get(g.id))
  rank_cmp_phantom = _rank_bucket_stats(_phantom_eligible, lambda g: _phantom_rank_map.get(g.id))
  rank_comparison = [{'label': b['label'], 'omen': b, 'phantom': p}
                     for b, p in zip(rank_cmp_ts, rank_cmp_phantom)]
  rank_comparison_n        = len(_ts_eligible)
  rank_comparison_n_phantom = len(_phantom_eligible)
  rank_comparison_primary = 'phantom' if sport in _PHANTOM_SPORTS else 'omen'

  # ── Movement Profile breakdown — monitoring sample size before this feeds
  # into the Omen Score (currently 0.5 neutral until each bucket hits MIN_N) ─
  _mv_games = [p for p in resolved if p.movement_profile]
  movement_stats = []
  for label in _MOVEMENT_PROFILES:
    bkt = [p for p in _mv_games if p.movement_profile == label]
    if not bkt:
      movement_stats.append({'label': label, 'n': 0, 'wr': None, 'roi': None, 'roi_n': 0})
      continue
    wins = sum(1 for p in bkt if ((p.home_prob or 0.5) >= 0.5) == bool(p.home_won))
    roi_vals = [p.pick_roi for p in bkt if p.pick_roi is not None]
    movement_stats.append({
      'label':  label,
      'n':      len(bkt),
      'wr':     round(100 * wins / len(bkt), 1),
      'roi':    round(100 * sum(roi_vals) / len(roi_vals), 1) if roi_vals else None,
      'roi_n':  len(roi_vals),
    })
  movement_weights = dict(_MOVEMENT_WEIGHTS.get(sport) or _default_movement_weights())
  movement_n_total = len(_mv_games)

  # ── Firing Efficiency Analysis ───────────────────────────────────────────────
  # Retroactively rank all resolved games with odds by the primary score
  # (Omen, or Phantom for _PHANTOM_SPORTS) within each day.
  # "Recommended N" = top-N picks per day by that score.
  _fire_games = []
  for p in resolved:
    if not p.home_odds or not p.away_odds or not p.home_prob:
      continue
    fav_home  = (p.home_prob or 0.5) >= 0.5
    model_won = fav_home == bool(p.home_won)
    pick_odds = p.home_odds if fav_home else p.away_odds
    roi = None
    if pick_odds:
      try:
        o = int(pick_odds)
        profit = o / 100.0 if o > 0 else 100.0 / (-o)
        roi = profit if model_won else -1.0
      except (TypeError, ValueError):
        pass
    td   = _omen_score(p.home_prob, p.home_odds, p.away_odds, p.factors_json, sport=sport, detail=True)
    lm   = _line_move_pct(p.home_prob, p.closing_home_odds or p.home_odds,
                          p.closing_away_odds or p.away_odds,
                          p.opening_home_odds, p.opening_away_odds)
    ts, _ = _primary_score(td, sport, line_move_pct=lm, clv_pct=p.pick_clv)
    signal_pct = lm if lm is not None else p.pick_clv
    m_val = max(0.0, min(1.0, 0.5 + signal_pct / 10.0)) if signal_pct is not None else 0.5
    mv_val = _movement_value(p.movement_profile, sport=sport)
    unf  = _unified_score(td, m_val, mv_val, pick_odds)
    edge = _pick_edge_pct(p.home_prob, p.home_odds, p.away_odds)
    _fire_games.append({
        'date': p.game_date,
        'ts':   ts,
        'unf':  unf,
        'won':  model_won,
        'roi':  roi,
        'edge': edge,
    })

  # Rank within each day (highest TS = rank 1), stable sort preserves order on ties
  _fire_games.sort(key=lambda x: (x['date'], -x['ts']))
  _fdate = None; _frank = 0
  for g in _fire_games:
    if g['date'] != _fdate:
      _fdate = g['date']; _frank = 1
    else:
      _frank += 1
    g['rec_rank'] = _frank

  # Separate rank within each day by Omen Score (highest = rank 1)
  from itertools import groupby as _fire_groupby
  for _dt, _grp in _fire_groupby(
      sorted(_fire_games, key=lambda x: (x['date'], -x['unf'])), key=lambda x: x['date']
  ):
    for _urank, g in enumerate(_grp, 1):
      g['unf_rank'] = _urank

  def _fire_row(games, label, n_pick=None):
    if not games:
      return None
    total = len(games)
    wins  = sum(1 for g in games if g['won'])
    prof  = sum(1 for g in games if g['roi'] is not None and g['roi'] > 0)
    roi_v = [g['roi']  for g in games if g['roi']  is not None]
    edg_v = [g['edge'] for g in games if g['edge'] is not None]
    roi_avg = round(sum(roi_v) / len(roi_v) * 100, 1) if roi_v else None
    return {
        'label':      label,
        'n_pick':     n_pick,
        'count':      total,
        'win_rate':   round(wins  / total * 100, 1),
        'profitable': round(prof  / total * 100, 1),
        'avg_roi':    roi_avg,
        'avg_edge':   round(sum(edg_v) / len(edg_v), 1) if edg_v else None,
    }

  _all_row = _fire_row(_fire_games, 'All picks')
  firing_stats = []
  for _n, _lbl in [(1,'Top 1'),(2,'Top 2'),(3,'Top 3'),(5,'Top 5')]:
    row = _fire_row([g for g in _fire_games if g['rec_rank'] <= _n], _lbl, _n)
    if row:
      row['lift_roi'] = round((row['avg_roi'] or 0) - (_all_row['avg_roi'] or 0), 1) if _all_row else None
      row['lift_wr']  = round(row['win_rate'] - _all_row['win_rate'], 1) if _all_row else None
      row['lift_eff'] = round(row['profitable'] - _all_row['profitable'], 1) if _all_row else None
      firing_stats.append(row)
  if _all_row:
    _all_row['lift_roi'] = None; _all_row['lift_wr'] = None; _all_row['lift_eff'] = None
    firing_stats.append(_all_row)

  # Same Top-N breakdown, ranked by Omen Score instead of Omen Score

  # ROI by Omen Score bucket: recommended (top 3) vs all games with odds
  _fts_order = ['70+', '55–70', '42–55', '28–42', '< 28']
  def _fts_bkt(ts):
    if   ts >= 70: return '70+'
    elif ts >= 55: return '55–70'
    elif ts >= 42: return '42–55'
    elif ts >= 28: return '28–42'
    else:          return '< 28'
  _fbkt_all = {k: [] for k in _fts_order}
  _fbkt_rec = {k: [] for k in _fts_order}
  for g in _fire_games:
    bk = _fts_bkt(g['ts'])
    if g['roi'] is not None:
      _fbkt_all[bk].append(g['roi'])
      if g['rec_rank'] <= 3:
        _fbkt_rec[bk].append(g['roi'])
  firing_bucket_stats = []
  for lbl in _fts_order:
    av = _fbkt_all[lbl]; rv = _fbkt_rec[lbl]
    firing_bucket_stats.append({
        'label':   lbl,
        'all_n':   len(av),
        'all_roi': round(sum(av)/len(av)*100,1) if av else None,
        'rec_n':   len(rv),
        'rec_roi': round(sum(rv)/len(rv)*100,1) if rv else None,
    })

  _fire_days = len(set(g['date'] for g in _fire_games))

  # ── Enriched recent predictions (resolved only) ────────────
  # Spread tab only includes games actually graded against a real market
  # spread (spread_covered set, with both sides' prices on record) — same
  # gate _rb_extract_spread already enforces for the ★ Recommended Bets
  # replay, so a game that never got a tradable spread line can't show up
  # here as a graded "result" either. Moneyline tab is unaffected.
  _team_pfx = re.compile(r'^(?:Hm|Aw) ')
  enriched_preds = []
  if bet_type == 'spread':
    _spread_rows = [p for p in resolved
                    if p.spread_covered is not None and p.spread_home_price and p.spread_away_price]
    for p in _spread_rows[:40]:
      ts = _spread_omen_score(sport, p.factors_json, p.spread_pick_line,
                               p.spread_home_price, p.spread_away_price)
      fav_home  = (p.spread_cover_prob or 0.5) >= 0.5
      covered   = bool(p.spread_covered)
      pick_won  = (fav_home == covered)
      line      = p.spread_pick_line if p.spread_pick_line is not None else 0.0
      val       = line if fav_home else -line
      pick_team = p.home_team if fav_home else p.away_team
      pick_line = f"{'+' if val > 0 else ''}{val:g}"
      opp_team  = p.away_team if fav_home else p.home_team
      pick_prob = (p.spread_cover_prob if fav_home else 1.0 - p.spread_cover_prob) or 0.5
      _edge     = _pick_edge_pct(p.spread_cover_prob, p.spread_home_price, p.spread_away_price)
      covered_team = p.home_team if covered else p.away_team

      factors_display = []
      try:
        for label, contrib in (json.loads(p.factors_json or '[]') or []):
          if abs(contrib) < 0.01:
            continue
          points_home = contrib > 0
          clean = _team_pfx.sub('', label)
          helped = (points_home == covered)
          factors_display.append({
              'label':       clean,
              'contrib':     round(contrib, 3),
              'points_home': points_home,
              'helped':      helped,
          })
        factors_display.sort(key=lambda x: abs(x['contrib']), reverse=True)
      except Exception:
        pass

      enriched_preds.append({
          'game_date':  p.game_date,
          'away_team':  p.away_team,
          'home_team':  p.home_team,
          'home_prob':  None,
          'away_prob':  None,
          'pick_team':  pick_team,
          'pick_line':  pick_line,
          'opp_team':   opp_team,
          'pick_prob':  round(pick_prob * 100, 1),
          'pick_won':   pick_won,
          'actual_winner': covered_team,
          'home_score': p.home_score,
          'away_score': p.away_score,
          'omen_score': ts,
          'score_kind': 'omen',
          'edge':       _edge,
          'daily_rank': None,
          'phantom_rank': None,
          'factors':    factors_display,
      })
  else:
    for p in resolved[:40]:
      _omen_detail_p = _omen_score(p.home_prob, p.home_odds, p.away_odds, p.factors_json, sport=sport, detail=True)
      _lm_p = _line_move_pct(p.home_prob, p.closing_home_odds or p.home_odds,
                              p.closing_away_odds or p.away_odds,
                              p.opening_home_odds, p.opening_away_odds)
      ts, score_kind = _primary_score(_omen_detail_p, sport, line_move_pct=_lm_p, clv_pct=p.pick_clv)
      fav_home = (p.home_prob or 0.5) >= 0.5
      actual_home_won = bool(p.home_won)
      pick_won = (fav_home == actual_home_won)
      pick_team = p.home_team if fav_home else p.away_team
      opp_team  = p.away_team if fav_home else p.home_team
      pick_prob = (p.home_prob if fav_home else 1.0 - p.home_prob) or 0.5
      _edge = _pick_edge_pct(p.home_prob, p.home_odds, p.away_odds)

      factors_display = []
      try:
        for label, contrib in (json.loads(p.factors_json or '[]') or []):
          if abs(contrib) < 0.01:
            continue
          points_home = contrib > 0
          clean = _team_pfx.sub('', label)
          helped = (points_home == actual_home_won)
          factors_display.append({
              'label':       clean,
              'contrib':     round(contrib, 3),
              'points_home': points_home,
              'helped':      helped,
          })
        factors_display.sort(key=lambda x: abs(x['contrib']), reverse=True)
      except Exception:
        pass

      enriched_preds.append({
          'game_date':  p.game_date,
          'away_team':  p.away_team,
          'home_team':  p.home_team,
          'home_prob':  round(p.home_prob * 100, 1) if p.home_prob else None,
          'away_prob':  round((1.0 - p.home_prob) * 100, 1) if p.home_prob else None,
          'pick_team':  pick_team,
          'pick_line':  None,
          'opp_team':   opp_team,
          'pick_prob':  round(pick_prob * 100, 1),
          'pick_won':   pick_won,
          'actual_winner': p.home_team if actual_home_won else p.away_team,
          'home_score': p.home_score,
          'away_score': p.away_score,
          'omen_score': ts,
          'score_kind': score_kind,
          'edge':       _edge,
          'daily_rank': p.daily_rank,
          'phantom_rank': _phantom_rank_map.get(p.id),
          'factors':    factors_display,
      })

  # ── Group recent predictions by date for the drill-down view ────────────
  pred_days = []
  _day_map = {}
  for p in enriched_preds:
    d = p['game_date']
    if d not in _day_map:
      _day_map[d] = {'date': d, 'games': [], 'wins': 0, 'total': 0}
      pred_days.append(_day_map[d])
    grp = _day_map[d]
    grp['games'].append(p)
    grp['total'] += 1
    if p['pick_won']:
      grp['wins'] += 1
  for grp in pred_days:
    grp['losses'] = grp['total'] - grp['wins']
    grp['win_pct'] = round(grp['wins'] / grp['total'] * 100) if grp['total'] else 0
    try:
      _dt_obj = datetime.strptime(grp['date'], '%Y-%m-%d')
      grp['date_label'] = f"{_dt_obj.strftime('%a')} {_dt_obj.month}/{_dt_obj.day}"
    except ValueError:
      grp['date_label'] = grp['date']

  rec_bets = None if bet_type == 'total' else _recommended_bets_history(resolved, sport, bet_type)
  if bet_type == 'total':
    # The signal tables, recent slates and weekly trend below are all built
    # from moneyline/spread picks — nothing total-specific to show there.
    rank_stats = rank_comparison = movement_stats = firing_stats = None
    score_bucket_stats = market_agree_stats = consensus_stats = fav_dog_stats = None
    closing_dist_stats = dow_stats = travel_stats = spread_omen_bucket_stats = None
    factor_stats = trend_weeks = None
    pred_days, enriched_preds = [], []
  paper = _paper_ledger_context(sport, bet_type, request.args.get('snap'), request.args.get('pool'))

  resp = make_response(render_template('model_performance.html',
      vs_market=_vs_market(resolved) if bet_type == 'moneyline' else None,
      scorecard=_model_scorecard(),
      rec_bets=rec_bets,
      paper=paper,
      preds=preds[:40],
      total=len(preds),
      resolved=n,
      brier=brier,
      accuracy=accuracy,
      log_loss=log_loss_val,
      buckets=buckets,
      ml_pip_stats=ml_pip_stats,
      bet_type=bet_type,
      spread_stats=spread_stats,
      factor_stats=factor_stats,
      rank_stats=rank_stats,
      score_bucket_stats=score_bucket_stats,
      spread_omen_bucket_stats=spread_omen_bucket_stats,
      market_agree_stats=market_agree_stats,
      consensus_stats=consensus_stats,
      fav_dog_stats=fav_dog_stats,
      closing_dist_stats=closing_dist_stats,
      dow_stats=dow_stats,
      travel_stats=travel_stats,
      trend_weeks=trend_weeks,
      baseline_wr=round(baseline_wr, 1) if baseline_wr is not None else None,
      baseline_roi=round(baseline_roi, 1) if baseline_roi is not None else None,
      sport=sport,
      subnav_sport=sport,
      sports=_MODEL_SPORTS,
      sport_meta=_SPORT_META[sport],
      enriched_preds=enriched_preds,
      pred_days=pred_days,
      rank_comparison=rank_comparison,
      rank_comparison_n=rank_comparison_n,
      rank_comparison_n_phantom=rank_comparison_n_phantom,
      rank_comparison_primary=rank_comparison_primary,
      movement_stats=movement_stats,
      movement_weights=movement_weights,
      movement_n_total=movement_n_total,
      firing_stats=firing_stats,
      firing_bucket_stats=firing_bucket_stats,
      fire_days=_fire_days,
      fire_total=len(_fire_games),
  ))
  return _set_last_sport_cookie(resp, sport)

def _pick_line(market, label):
  """Spread line off a rec label ("BUF -3.5" -> -3.5); 0 for moneyline.
  Labels are the only place the frozen spread line survives (GamePrediction
  stores rec_label, not the number), so it's parsed back out here."""
  if market != 'spread':
    return 0.0
  try:
    return float(str(label).rsplit(' ', 1)[-1])
  except (TypeError, ValueError):
    return None


def _rec_live(game, market, side, line):
  """Current game state for a recommendation row — status, score, clock and
  whether the pick is winning/losing right now (or won/lost, once Final).
  Same fields/logic as recLiveHtml() in _rec_status.html so the server
  render and the live-poll patch agree. `cover` is 'win'/'loss'/'push' or
  None when there's no score to judge yet."""
  status = game.get('status', 'Preview')
  away_s = _int_score((game.get('away') or {}).get('score'))
  home_s = _int_score((game.get('home') or {}).get('score'))
  ls = game.get('live_state') or {}
  clock = ''
  if status == 'Live':
    if ls.get('period'):
      clock = f"Q{ls['period']}" + (f" · {ls['display_clock']}" if ls.get('display_clock') else '')
    else:
      clock = ls.get('clock_text') or game.get('live_clock') or game.get('inning_info') or ''
  cover = None
  if status in ('Live', 'Final') and away_s is not None and home_s is not None \
     and side in ('home', 'away') and line is not None:
    mine, theirs = (home_s, away_s) if side == 'home' else (away_s, home_s)
    diff = mine + line - theirs
    cover = 'win' if diff > 0 else ('loss' if diff < 0 else 'push')
  return {'status': status, 'away_score': away_s, 'home_score': home_s,
          'clock': clock, 'cover': cover,
          'game_key': game.get('game_key', ''), 'market': market,
          'side': side, 'line': line}


def _edge_recommendations(days, sport, limit=15):
  """Primary-score-ranked recommendation list for the non-MLB sports (MLB has
  its own full table, filtered separately by _mlb_star_pick since that
  table's columns are ML-specific). `days` is the schedule list of
  {'games': [...]}. Name kept for the existing call sites even though the
  sort key is the primary score, not edge — see the sort below. Omen Score
  for most sports, Phantom Score for _PHANTOM_SPORTS (currently CFB here;
  MLB's own table handles itself) — see _primary_score.

  Built directly from _best_market_pick — the same single source of truth
  that decides the ★ on each game's card — so this list is exactly the set
  of games that render a star below, whichever market (ML/Spread/Total)
  earned it, with no separate mirrored threshold logic to keep in sync for
  games still in Preview.

  Live/Final games are reconstructed from GamePrediction's rec_* snapshot
  (frozen by _upsert_predictions the moment the game leaves Preview) instead
  of calling _best_market_pick directly, which unconditionally returns None
  for Live/Final (see its status check) — that exclusion is what made a
  game recommended pre-game vanish from this list once it started. Mirrors
  how _mlb_candidates already reconstructs MLB's own table from this same
  table for Live/Final games."""
  preds = _fetch_predictions_map(days, sport)
  recommended = []
  for day in (days or []):
    for game in day.get('games', []):
      status    = game.get('status', 'Preview')
      home_name = (game.get('home') or {}).get('name', '')
      away_name = (game.get('away') or {}).get('name', '')

      if status == 'Preview':
        pick = _best_market_pick(game)
        if not pick:
          continue
        # Moneyline primary score — informative on every row regardless of
        # which market earned the ★ (same convention as MLB's table), since
        # it's read off the game's own home_prob/odds, not the picked market.
        model = game.get('model') or {}
        odds  = game.get('odds') or {}
        omen_score = None
        score_kind = 'omen'
        hp, ho, ao = model.get('home_prob'), odds.get('home_best'), odds.get('away_best')
        if hp is not None and ho is not None and ao is not None:
          factors_json = json.dumps(model.get('factors') or [])
          omen_detail = _omen_score(hp, ho, ao, factors_json, sport=sport, detail=True)
          line_move_pct = None
          if sport in _PHANTOM_SPORTS:
            open_h, open_a = odds.get('opening_home'), odds.get('opening_away')
            if open_h and open_a:
              vf_h_open, vf_a_open = _vig_free_implied(open_h, open_a)
              if vf_h_open is not None:
                fav_home   = hp >= 0.5
                pick_open  = vf_h_open if fav_home else vf_a_open
                pick_curr  = odds.get('home_implied') if fav_home else odds.get('away_implied')
                if pick_curr is not None:
                  line_move_pct = round((pick_curr - pick_open) * 100, 2)
          omen_score, score_kind = _primary_score(omen_detail, sport, line_move_pct=line_move_pct)
      else:
        # Live/Final — pull the frozen pick + the frozen pre-game home_prob/
        # odds/factors (never the game dict's current odds, which may have
        # moved or gone off the board since kickoff).
        gdate = _et_date(game.get('game_time_utc') or '')
        stored = preds.get((gdate, home_name, away_name))
        if not stored or not stored.rec_market:
          continue
        pick = {'market': stored.rec_market, 'side': stored.rec_side,
                'abbr': stored.rec_abbr, 'label': stored.rec_label,
                'edge': stored.rec_edge, 'kelly': stored.rec_kelly,
                'amer_odds': stored.rec_amer_odds, 'ev_pct': stored.rec_ev_pct,
                'pick_rank': stored.rec_pick_rank, 'pips': stored.rec_pips}
        omen_score = None
        score_kind = 'omen'
        if stored.home_prob is not None and stored.home_odds and stored.away_odds:
          omen_detail = _omen_score(stored.home_prob, stored.home_odds, stored.away_odds,
                                     stored.factors_json or '[]', sport=sport, detail=True)
          omen_score, score_kind = _primary_score(omen_detail, sport, line_move_pct=None)

      k_f = pick['kelly']
      if k_f >= 0.10:   k_label, k_cls = 'Strong', 'edge-pos'
      elif k_f >= 0.05: k_label, k_cls = 'Value',  'edge-pos'
      else:             k_label, k_cls = 'Lean',   'edge-neutral'

      # Final outcome, if graded — read off game['graded'] (already attached
      # by _attach_graded_results, called before this in every route) rather
      # than re-deriving win/loss here, so this always agrees with the
      # Model Performance page. None for Preview/Live (no result yet).
      outcome = None
      if status == 'Final':
        graded = (game.get('graded') or {}).get(pick['market'])
        if graded is not None:
          outcome = graded.get('won')

      # Sort key for the table below — the primary score, not edge (matches
      # MLB's own all_candidates/best_bets, which has always sorted this way).
      recommended.append({
          'game':         game,
          'market':       pick['market'],
          'pick_side':    pick['side'],
          'pick_abbr':    pick['abbr'],
          'pick_label':   pick['label'],
          'pick_rank':    pick['pick_rank'],
          'amer_odds':    pick['amer_odds'],
          'edge':         pick['edge'],
          'ev_pct':       pick['ev_pct'],
          'k_label':      k_label,
          'k_cls':        k_cls,
          'pips':         pick['pips'],
          'omen_score':   omen_score,
          'score_kind':   score_kind,
          'status':       status,
          'outcome':      outcome,
          'live':         _rec_live(game, pick['market'], pick['side'],
                                    _pick_line(pick['market'], pick['label'])),
      })

  recommended.sort(key=lambda r: -(r['omen_score'] if r['omen_score'] is not None else -1))
  return recommended[:limit]


@app.route('/nhl')
def nhl_schedule():
  day_nav = _build_day_nav(request.args.get('offset', default=0, type=int))
  schedule = nhl_api.build_schedule_context(target_date=day_nav['date'])
  _upsert_predictions(schedule, 'NHL')
  _stamp_confidence_blend(schedule, 'NHL')
  _stamp_movement(schedule, 'NHL')
  _stamp_dow(schedule, 'NHL')
  _attach_graded_results(schedule, 'NHL')
  _mark_favorites(schedule, 'NHL')
  recommended = _edge_recommendations(schedule, 'NHL')
  try:
    slate = slate_overview.build(schedule[0]['games'], 'nhl') if schedule else None
  except Exception:
    app.logger.exception('slate overview failed')
    slate = None
  resp = make_response(render_template('nhl_schedule.html', schedule=schedule, subnav_sport='NHL',
                         recommended=recommended, day_nav=day_nav, slate=slate))
  return _set_last_sport_cookie(resp, 'NHL')

@app.route('/nhl/game/<game_id>')
def nhl_game_detail_page(game_id):
  detail = nhl_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('nhl_schedule'))

  game, _date_str = nhl_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None

  return render_template('game_detail.html', detail=detail, game=game,
                          subnav_sport='NHL',
                          schedule_endpoint='nhl_schedule',
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

@app.route('/nba')
def nba_schedule():
  day_nav = _build_day_nav(request.args.get('offset', default=0, type=int))
  schedule = nba_api.build_schedule_context(target_date=day_nav['date'])
  _upsert_predictions(schedule, 'NBA')
  _stamp_confidence_blend(schedule, 'NBA')
  _stamp_movement(schedule, 'NBA')
  _stamp_dow(schedule, 'NBA')
  _attach_graded_results(schedule, 'NBA')
  _mark_favorites(schedule, 'NBA')
  recommended = _edge_recommendations(schedule, 'NBA')
  # Map + "at a glance" facts — built only from data already in `schedule`;
  # never let it take the page down.
  try:
    slate = slate_overview.build(schedule[0]['games'], 'nba') if schedule else None
  except Exception:
    app.logger.exception('slate overview failed')
    slate = None
  resp = make_response(render_template('nba_schedule.html', schedule=schedule, subnav_sport='NBA',
                         recommended=recommended, day_nav=day_nav, slate=slate))
  return _set_last_sport_cookie(resp, 'NBA')

@app.route('/nba/game/<game_id>')
def nba_game_detail_page(game_id):
  detail = nba_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('nba_schedule'))

  game, _date_str = nba_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None
  extra = []
  if game and game.get('lineups'):
    extra.append('_nba_lineups.html')

  return render_template('game_detail.html', detail=detail, game=game,
                          subnav_sport='NBA',
                          schedule_endpoint='nba_schedule',
                          extra_panels=extra,
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

@app.route('/wnba')
def wnba_schedule():
  day_nav = _build_day_nav(request.args.get('offset', default=0, type=int))
  schedule = wnba_api.build_schedule_context(target_date=day_nav['date'])
  _upsert_predictions(schedule, 'WNBA')
  _stamp_confidence_blend(schedule, 'WNBA')
  _stamp_movement(schedule, 'WNBA')
  _stamp_dow(schedule, 'WNBA')
  _attach_graded_results(schedule, 'WNBA')
  _mark_favorites(schedule, 'WNBA')
  recommended = _edge_recommendations(schedule, 'WNBA')
  try:
    slate = slate_overview.build(schedule[0]['games'], 'wnba') if schedule else None
  except Exception:
    app.logger.exception('slate overview failed')
    slate = None
  resp = make_response(render_template('wnba_schedule.html', schedule=schedule, subnav_sport='WNBA',
                         recommended=recommended, day_nav=day_nav, slate=slate))
  return _set_last_sport_cookie(resp, 'WNBA')

@app.route('/wnba/game/<game_id>')
def wnba_game_detail_page(game_id):
  detail = wnba_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('wnba_schedule'))

  game, _date_str = wnba_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None
  extra = []
  if game and game.get('lineups'):
    extra.append('_nba_lineups.html')

  return render_template('game_detail.html', detail=detail, game=game,
                          subnav_sport='WNBA',
                          schedule_endpoint='wnba_schedule',
                          extra_panels=extra,
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

@app.route('/cbb')
def cbb_schedule():
  day_nav = _build_day_nav(request.args.get('offset', default=0, type=int))
  schedule = cbb_api.build_schedule_context(target_date=day_nav['date'])
  _upsert_predictions(schedule, 'CBB')
  _stamp_confidence_blend(schedule, 'CBB')
  _stamp_movement(schedule, 'CBB')
  _stamp_dow(schedule, 'CBB')
  _attach_graded_results(schedule, 'CBB')
  _mark_favorites(schedule, 'CBB')
  recommended = _edge_recommendations(schedule, 'CBB')
  slate = None   # slate_overview's arena map has no college venues
  conferences = sorted({t['conference'] for d in schedule for g in d['games']
                        for t in (g['home'], g['away']) if t.get('conference')})
  resp = make_response(render_template('cbb_schedule.html', schedule=schedule, subnav_sport='CBB',
                         recommended=recommended, day_nav=day_nav, slate=slate,
                         conferences=conferences))
  return _set_last_sport_cookie(resp, 'CBB')

@app.route('/cbb/ratings')
def cbb_ratings_page():
  rows = cbb_api.get_power_ratings()
  conf = request.args.get('conf') or ''
  all_confs = sorted({r[1].get('conference') for r in rows if r[1].get('conference')})
  if conf:
    rows = [r for r in rows if r[1].get('conference') == conf]
  return render_template('cbb_ratings.html', rows=rows, conf=conf, conferences=all_confs,
                         subnav_sport='CBB')

@app.route('/cbb/game/<game_id>')
def cbb_game_detail_page(game_id):
  detail = cbb_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('cbb_schedule'))

  game, _date_str = cbb_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None
  return render_template('game_detail.html', detail=detail, game=game,
                          subnav_sport='CBB',
                          schedule_endpoint='cbb_schedule',
                          extra_panels=['_cbb_ratings_panel.html'] if game else [],
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

@app.route('/nfl')
def nfl_schedule():
  week = request.args.get('week', type=int)
  week_ctx = nfl_api.build_week_schedule_context(week)
  _upsert_predictions(week_ctx['days'], 'NFL')
  _stamp_confidence_blend(week_ctx['days'], 'NFL')
  _stamp_movement(week_ctx['days'], 'NFL')
  _stamp_dow(week_ctx['days'], 'NFL')
  _attach_graded_results(week_ctx['days'], 'NFL')
  _mark_favorites(week_ctx['days'], 'NFL')

  import odds_api as _oa
  odds_last_fetch = _oa.get_last_fetch_time()
  odds_next_fetch = _oa.get_next_fetch_time()

  # Map + "at a glance" facts for just today's slate within the week (a
  # bye day with nothing today just shows nothing, same as the other
  # sports' daily pages) — never let it take the page down.
  try:
    _today_day = next((d for d in week_ctx['days'] if d.get('is_today')), None)
    slate = slate_overview.build(_today_day['games'], 'nfl') if _today_day else None
  except Exception:
    app.logger.exception('slate overview failed')
    slate = None

  resp = make_response(render_template('nfl_schedule.html', week_ctx=week_ctx, subnav_sport='NFL',
                         recommended=_edge_recommendations(week_ctx['days'], 'NFL'),
                         odds_last_fetch=odds_last_fetch,
                         odds_next_fetch=odds_next_fetch, slate=slate))
  return _set_last_sport_cookie(resp, 'NFL')

@app.route('/nfl/game/<game_id>')
def nfl_game_detail_page(game_id):
  detail = nfl_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('nfl_schedule'))

  # game_detail.html's shared pieces (game_center_extras, extra panels)
  # expect the plain schedule `game` dict, which build_game_detail() doesn't
  # produce (it returns the richer page-specific contract above), so
  # re-fetch it rather than reshaping one into the other.
  game, season, week = nfl_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None
  # DraftKings' projected score: each side's implied points from spread and total.
  proj_score = None
  if game:
    try:
      lines = _nfl_game_lines([game])
      a, h = lines.get(detail['teams']['away']['abbr']), lines.get(detail['teams']['home']['abbr'])
      if a and h:
        proj_score = {'away': a['implied'], 'home': h['implied'], 'total': h['total']}
    except Exception:
      app.logger.exception('projected score failed')

  return render_template('game_detail.html', detail=detail, game=game, week=week,
                          subnav_sport='NFL',
                          schedule_endpoint='nfl_schedule',
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail), proj_score=proj_score)

def _nfl_implied_points_by_team(games, live_odds=None):
  """{team_abbr: market-implied points} for these games (see _nfl_game_lines)."""
  return {a: v['implied'] for a, v in _nfl_game_lines(games, live_odds).items()}


def _nfl_game_lines(games, live_odds=None):
  """{team_abbr: {'spread', 'total', 'implied'}} for these games, spread from
  that team's side (negative = favored). live_odds: optional {game_id: odds
  dict} (home_spread/total_line) from the full schedule pipeline; otherwise
  the line GamePrediction holds (updated while Preview, frozen at kickoff)."""
  dates = {_et_date(g.get('game_time_utc') or '') for g in games}
  preds = {}
  if dates:
    for p in GamePrediction.query.filter(GamePrediction.sport == 'NFL', GamePrediction.game_date.in_(dates)).all():
      preds[(p.game_date, p.home_team, p.away_team)] = p
  out = {}
  for g in games:
    home, away = g.get('home') or {}, g.get('away') or {}
    spread = total = None
    o = (live_odds or {}).get(g.get('game_id')) or {}
    if o.get('home_spread') is not None and o.get('total_line') is not None:
      spread, total = o['home_spread'], o['total_line']
    else:
      p = preds.get((_et_date(g.get('game_time_utc') or ''), home.get('name'), away.get('name')))
      if p is not None:
        spread, total = p.spread_pick_line, p.total_pick_line
    for t, is_home in ((home, True), (away, False)):
      imp = nfl_fantasy.implied_team_points(spread, total, is_home)
      if imp is not None and t.get('abbr'):
        out[t['abbr']] = {'spread': spread if is_home else -spread, 'total': total, 'implied': imp}
  return out


_nfl_snapshot_last = {}


def _snapshot_nfl_projections(pool, games, season, week, force=False):
  """Upsert NflProjectionSnapshot for players whose game hasn't started.
  Page loads call this at most every 20 minutes per week; the scheduled
  _snapshot_nfl_projections_job passes force=True. Never raises."""
  key = (season, week)
  if not force and time.time() - _nfl_snapshot_last.get(key, 0) < 1200:
    return
  _nfl_snapshot_last[key] = time.time()
  try:
    upcoming = {}
    for g in games:
      if g.get('status') == 'Preview':
        for side in ('home', 'away'):
          if (g.get(side) or {}).get('abbr'):
            upcoming[g[side]['abbr']] = g['game_id']
    rows = {r.player_id: r for r in NflProjectionSnapshot.query.filter_by(season=season, week=week).all()}
    for p in pool:
      gid = upcoming.get(p.get('team'))
      if not gid or p['position'] == 'DST' or p.get('projection') is None:
        continue
      r = rows.get(p['id'])
      if r is None:
        r = NflProjectionSnapshot(season=season, week=week, player_id=p['id'])
        db.session.add(r)
      r.game_id, r.player_name, r.position, r.team = gid, p['name'], p['position'], p.get('team')
      r.projection, r.combined = p['projection'], p.get('combined')
      r.comb_floor, r.comb_ceiling, r.implied_pts = p.get('comb_floor'), p.get('comb_ceiling'), p.get('implied_pts')
      r.sim_median = p.get('sim_median') if p.get('game_id') else None
      r.recorded_at = datetime.now(timezone.utc)
    db.session.commit()
  except Exception:
    db.session.rollback()
    app.logger.exception('projection snapshot failed')


@app.route('/nfl/lineup')
def nfl_lineup():
  """Weekly salary-cap lineup builder — see nfl_fantasy.py's module
  docstring for the engine (synthetic salaries, fitted projections, exact
  ILP optimizer). `games` (optional query param): comma-separated game_ids
  to restrict the player pool to — this is how "only the 1pm/4pm slate"
  (or any other subset) gets expressed; omitted/empty means every game in
  the week is eligible. `cap`, `req_<pos>`, and `stack_min` (optional):
  override the salary cap / roster position counts / QB-stack requirement
  for this request only — nothing is persisted, each is just a query param
  on the same form/page-reload. `objective` (optional: 'projection'
  [default] / 'sim_median' / 'sim_ceiling' / 'risk_adjusted'): which
  per-player field optimize_lineup() maximizes — 'sim_median'/'sim_ceiling'
  come from nfl_game_simulator.py's daily Monte Carlo run (see nfl_fantasy.
  attach_sim_data()), falling back to 'projection' for any player (e.g.
  every DST) the simulator doesn't cover. 'risk_adjusted' instead penalizes
  'projection' by that player's OWN week-to-week scoring volatility (see
  nfl_fantasy.rolling_stddev()/RISK_PENALTY_K) — a consistent performer
  outranks a boom-bust one with the same raw projection, unlike every
  other objective here. `total_projection` on the
  result is always summed from 'projection' regardless, so the page can
  show what a sim-optimized lineup is "really" projected at. `sim_range`
  is the chosen lineup's TRUE joint simulated distribution (floor/
  median/mean/ceiling), honoring within-game correlation between
  teammates — see nfl_fantasy.evaluate_lineup_distribution().

  Uses nfl_api.build_week_games_light() rather than build_week_schedule_
  context() — this page never renders odds/model/weather/injury data, so
  there's no reason to pay for the full /nfl pipeline (that function's own
  docstring attributes ~3.3s of a ~5.6s cold load to work this page
  doesn't use at all)."""
  week = request.args.get('week', type=int)
  week_ctx = nfl_api.build_week_games_light(week)

  all_games = week_ctx['games']
  # `fmt`: 'standard' (classic 9-man roster) or 'single' (one game, MVP at
  # 1.5x + 5 AnyFLEX — see nfl_fantasy.optimize_single_game()).
  fmt = 'single' if request.args.get('fmt') == 'single' else 'standard'
  single = fmt == 'single'
  if 'filtered' in request.args:
    selected_ids = set(request.args.getlist('games'))
  else:
    selected_ids = {g['game_id'] for g in all_games}
  if single:
    # Exactly one game. Keep the first picked one (in kickoff order) if any,
    # else default to the next game that hasn't started, else the last one.
    picked = [g for g in all_games if g['game_id'] in selected_ids] if 'filtered' in request.args else []
    if not picked and all_games:
      now_iso = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M')
      upcoming = [g for g in all_games if (g.get('game_time_utc') or '') >= now_iso]
      picked = upcoming or all_games[-1:]
    selected_ids = {picked[0]['game_id']} if picked else set()
  selected_games = [g for g in all_games if g['game_id'] in selected_ids]

  # Group games into DFS slate windows (Thursday, international, Sunday
  # 1pm/4pm, Sunday/Monday night) so the picker can offer a one-click
  # "select all in this group" per window instead of one flat checklist.
  slot_buckets = defaultdict(list)
  for g in all_games:
    slot_key, _ = nfl_fantasy.classify_slate_slot(g['game_time_utc'])
    slot_buckets[slot_key].append(g)
  games_by_slot = [
    {'key': key, 'label': label, 'games': slot_buckets[key]}
    for key, label in nfl_fantasy.SLOT_ORDER if slot_buckets.get(key)
  ]

  def _clamp(val, lo, hi, default):
    return default if val is None else max(lo, min(hi, val))

  salary_cap = _clamp(request.args.get('cap', type=int), 20000, 200000,
                      nfl_fantasy.SINGLE_GAME_CAP if single else nfl_fantasy.SALARY_CAP)
  salary_cap = int(round(salary_cap / nfl_fantasy.SALARY_STEP)) * nfl_fantasy.SALARY_STEP
  roster_requirements = {
    pos: _clamp(request.args.get(f'req_{pos.lower()}', type=int), 0, 6, nfl_fantasy.ROSTER_REQUIREMENTS[pos])
    for pos in ('QB', 'RB', 'WR', 'TE', 'FLEX', 'DST')
  }
  stack_min = 0 if single else _clamp(request.args.get('stack_min', type=int), 0, 2, 0)
  target = _clamp(request.args.get('target', type=int), 30, 250, 100 if single else 150)
  mvp_salary_mult = nfl_fantasy.SINGLE_GAME_MVP_SALARY_MULT
  if request.args.get('mvp_sal') in ('1', '1.0'):
    mvp_salary_mult = 1.0
  locks = [pid for pid in request.args.getlist('lock') if pid]
  bans = set(pid for pid in request.args.getlist('ban') if pid)

  season, wk = week_ctx['season'], week_ctx['week']
  pool = nfl_fantasy.build_player_pool(selected_games) if selected_games else []
  if single:
    pool = [p for p in pool if p['position'] in nfl_fantasy.SINGLE_GAME_POSITIONS]
    nfl_fantasy.assign_single_game_salaries(pool)
  else:
    nfl_fantasy.assign_salaries(pool)
  draws_by_id = {}
  if pool:
    nfl_fantasy.attach_sim_data(pool, season, wk)
    draws_by_id = {pid: r['sim'] for pid, r in nfl_fantasy._sim_rows_by_player(season, wk).items() if r.get('sim')}
    nfl_fantasy.attach_combined(pool, _nfl_implied_points_by_team(selected_games))
    if not single and len(selected_games) == len(all_games):
      _snapshot_nfl_projections(pool, all_games, season, wk)

  # Real FanDuel prices (uploaded players-list CSV, see nfl_fd_salaries.py).
  # When a stored slate covers the games on screen, its prices replace the
  # synthetic ones for builds (unless ?prices=model) and players FanDuel
  # doesn't list are left out of builds. 'model_salary' keeps our own price
  # either way, so the value column can compare the two.
  fd_slates = _nfl_fd_slates(season, wk) if all_games else {}
  fd_slate_id = nfl_fd_salaries.pick_slate(fd_slates, selected_games, single)
  use_fd = bool(fd_slate_id) and request.args.get('prices') != 'model'
  fd_info = None
  if fd_slate_id:
    matched = nfl_fd_salaries.match_pool(pool, fd_slates[fd_slate_id])
    for p in pool:
      r = matched.get(p['id'])
      p['model_salary'] = p['salary']
      p['fd_salary'] = r['salary'] if r else None
      p['fd_fppg'] = r['fppg'] if r else None
      p['price_gap'] = p['model_salary'] - r['salary'] if r else None
      p['fd_injury'] = r['injury'] if r else ''
      p['fd_out'] = bool(r) and r['injury'] in nfl_fd_salaries.FD_OUT
      if use_fd and r:
        p['salary'] = r['salary']
    fd_info = {'slate_id': fd_slate_id, 'use': use_fd, 'matched': len(matched), 'pool': len(pool),
               'games': len({r['game'] for r in fd_slates[fd_slate_id]}),
               'unmatched': [p['name'] for p in pool if p.get('fd_salary') is None][:8],
               'out': [f"{p['name']} ({p['fd_injury']})" for p in pool if p.get('fd_out')]}

  # Likely out: projected for real volume but the simulator (which reads the
  # current depth chart) barely plays them — the Week 7 zeros all looked like
  # this. Never used in a build; shown flagged in the player table.
  for p in pool:
    p['likely_out'] = bool(p.get('game_id')) and p['projection'] >= 12 and p['sim_median'] < 2.5

  # Matchup adjustment (see nfl_fantasy.matchup_factor): every player gets
  # adj_floor/adj_median/adj_ceiling; builds only use them when ?adj=1.
  _s = Setting.query.first()
  damping = _s.matchup_damping if _s and _s.matchup_damping is not None else nfl_fantasy.DEFAULT_MATCHUP_DAMPING
  use_adj = request.args.get('adj') == '1'
  if pool:
    _profile = _nfl_league_defense_profile(season)
    _abbr_to_id = {v: k for k, v in _nfl_team_abbrev_map().items()}
    for p in pool:
      opp_id = _abbr_to_id.get(p.get('opponent'))
      card = (_nfl_build_matchup_card(_profile, opp_id, p['position'])
              if opp_id and p['position'] != 'DST' else None)
      p['mpct'] = round(card['pct']) if card else None
      p['mgrade'] = card['grade'] if card else None
      p['mtone'] = card['tone'] if card else 'neutral'
      k = nfl_fantasy.matchup_factor(p['mpct'], damping)
      p['adj_floor'] = round(p['sim_floor'] * k, 2)
      p['adj_median'] = round(p['sim_median'] * k, 2)
      p['adj_ceiling'] = round(p['sim_ceiling'] * k, 2)

  usable = [p for p in pool if not p['likely_out'] and not p.get('fd_out')
            and (not use_fd or p.get('fd_salary') is not None)]
  build_pool = [p for p in usable if p['id'] not in bans]
  lock_ids = [pid for pid in locks if pid not in bans]
  ladder = {pos: nfl_fantasy.start_sit_ladder(usable, pos) for pos in ('QB', 'RB', 'WR', 'TE')}

  def _build(objective, with_locks=True):
    pool_ = build_pool if with_locks else usable
    if not pool_:
      return None
    if single:
      res = nfl_fantasy.optimize_single_game(pool_, cap=salary_cap, objective=objective,
                                             locks=lock_ids if with_locks else None,
                                             mvp_salary_mult=mvp_salary_mult)
    else:
      res = nfl_fantasy.optimize_lineup(pool_, cap=salary_cap, roster_requirements=roster_requirements,
                                        objective=objective, stack_min=stack_min,
                                        locks=lock_ids if with_locks else None)
    if not res:
      return None
    dist = nfl_fantasy.evaluate_lineup_distribution(res['lineup'], season, wk)
    res['draws'] = None
    if dist:
      d = dist.pop('draws')
      dist['p_target'] = round(sum(1 for v in d if v >= target) / len(d) * 100)
      res['draws'] = [round(v, 1) for v in d]
    res['dist'] = dist
    res['total_objective'] = round(sum(p[objective] * p.get('mult', 1.0) for p in res['lineup']), 1)
    return res

  build_defs = [
    ('safe', 'Safe', 'sim_floor', "Maximizes every player's sim floor (10th percentile). Fewest disasters."),
    ('bal', 'Balanced', 'sim_median', 'Maximizes sim median. The middle-of-the-road build.'),
    ('ceil', 'Ceiling', 'sim_ceiling', "Maximizes every player's sim ceiling (80th percentile). For top-heavy contests."),
  ]
  if use_adj:
    build_defs = [(k, l, o.replace('sim_', 'adj_'), d.replace('sim ', 'matchup-adjusted sim ', 1))
                  for k, l, o, d in build_defs]
  builds = []
  for key, label, objective, desc in build_defs:
    res = _build(objective)
    base = _build(objective, with_locks=False) if (locks or bans) else None
    builds.append({'key': key, 'label': label, 'objective': objective, 'desc': desc, 'res': res,
                   'delta': (round(res['dist']['median'] - base['dist']['median'], 1)
                             if res and base and res.get('dist') and base.get('dist') else None)})
  balanced = builds[1]['res']
  in_balanced = {p['id'] for p in balanced['lineup']} if balanced else set()

  # Player density curves for the table: 2-pt bins from -5 to 45, smoothed.
  def _curve(d):
    bins = [0] * 25
    for v in d:
      bins[max(0, min(24, int((v + 5) // 2)))] += 1
    sm = [(bins[max(0, i - 1)] + 2 * bins[i] + bins[min(24, i + 1)]) / 4 for i in range(25)]
    peak = max(sm) or 1
    pts = ['0,26'] + [f"{(i + 0.5) / 25 * 100:.1f},{26 - v / peak * 23:.1f}" for i, v in enumerate(sm)] + ['100,26']
    return ' '.join(pts)
  for p in pool:
    d = draws_by_id.get(p['id'])
    # Curve matches the calibrated floor/ceiling; stacks below keep the raw,
    # index-paired draws (calibrate_draws sorts, which would break pairing).
    p['curve'] = _curve(nfl_fantasy.calibrate_draws(d, p['position'], p.get('sim_median'))) if d else None
    p['median_x'] = round(max(0, min(100, (p['sim_median'] + 5) / 50 * 100)), 1)
    p['value_per_k'] = round(p['sim_median'] / (p['salary'] / 1000), 2) if p['salary'] else None
  # Value tag (context, not a pick — nfl_value_backtest.py grades it): FanDuel
  # charges at least $500 less than our model would, and the sim's points per
  # real $1k are at or above the pool median. Only with real prices loaded.
  if use_fd:
    vals = sorted(p['value_per_k'] for p in usable if p.get('value_per_k') is not None)
    med_val = vals[len(vals) // 2] if vals else None
    for p in pool:
      p['fd_value'] = bool(med_val is not None and p.get('price_gap') is not None and p['price_gap'] >= 500
                           and p.get('value_per_k') is not None and p['value_per_k'] >= med_val
                           and not p['likely_out'] and not p.get('fd_out'))

  # Stacks: QB + his own WR/TE, judged on PAIRED draws (same simulated game),
  # so "both boom" is the joint rate, not two marginals multiplied.
  stacks = []
  for q in (p for p in usable if p['position'] == 'QB' and p['id'] in draws_by_id):
    for w in (p for p in usable if p['position'] in ('WR', 'TE') and p['team'] == q['team'] and p['id'] in draws_by_id):
      a, b = draws_by_id[q['id']], draws_by_id[w['id']]
      if len(a) != len(b):
        continue  # pre-fix row holding only touched runs: index i isn't the same game
      n = len(a)
      tot = sorted(a[i] + b[i] for i in range(n))
      w_boom = nfl_fantasy.BOOM_BUST_THRESHOLDS[w['position']][0]
      stacks.append({'team': q['team'], 'opp': q.get('opponent'), 'qb': q['name'], 'wr': w['name'],
                     'med': round(tot[n // 2], 1), 'ceil': round(tot[int(0.8 * (n - 1))], 1),
                     'both_boom': round(sum(1 for i in range(n) if a[i] >= 20 and b[i] >= w_boom) / n * 100),
                     'sal': q['salary'] + w['salary']})
  stacks.sort(key=lambda s: -s['ceil'])

  sim_games = nfl_stats_db.get_sim_game_summary_db(season, wk) if all_games else {}
  sim_players = nfl_stats_db.get_sim_results_db(season, wk) if all_games else {}
  for g in all_games:
    sg = sim_games.get(g['game_id'])
    g['sim'] = sg
    g['slot_key'] = nfl_fantasy.classify_slate_slot(g['game_time_utc'])[0]
    if sg:
      teams = sim_players.get(g['game_id'], {})
      g['sim_starters'] = []
      for side in ('away', 'home'):
        rows = teams.get(g[side].get('id')) or teams.get(str(g[side].get('id'))) or []
        starters = [r['player'] for r in _nfl_sim_card_starters(rows) if r['player'] and r['slot'] != 'DST'][:5]
        g['sim_starters'].append({'team': g[side]['abbrev'], 'players': starters})

  # Post-mortem: every settled week's persisted recap, scored as share of
  # that week's best possible lineup per method.
  recap_rows = [r for r in NflRecapWeek.query.filter_by(season=season, is_feasible=True).order_by(NflRecapWeek.week).all()
                if r.best_actual]
  recap = None
  if recap_rows:
    methods = [('Projection', 'recommended_actual'), ('Sim median', 'sim_median_actual'), ('Sim ceiling', 'sim_ceiling_actual')]
    rows = [r for r in recap_rows if all(getattr(r, f) is not None for _, f in methods)]
    if rows:
      winners = [max(methods, key=lambda m: getattr(r, m[1]))[0] for r in rows]
      recap = {'weeks': len(rows), 'methods': [
        {'label': lbl, 'share': round(sum(getattr(r, f) for r in rows) / sum(r.best_actual for r in rows) * 100, 1),
         'won': winners.count(lbl)} for lbl, f in methods]}
      last = rows[-1]
      zeros = [p for p in json.loads(last.sim_median_players_json or '[]') + json.loads(last.recommended_players_json or '[]')
               if p.get('actual') == 0 and p.get('projection')]
      seen = set()
      recap['zeros'] = [z for z in zeros if not (z['id'] in seen or seen.add(z['id']))][:5]
      recap['zeros_week'] = last.week

  by_position = defaultdict(list)
  for p in pool:
    by_position[p['position']].append(p)
  for players in by_position.values():
    players.sort(key=lambda p: p['projection'], reverse=True)
    for i, p in enumerate(players, start=1):
      p['position_rank'] = i
  pool.sort(key=lambda p: p['sim_median'], reverse=True)

  req_parts = [f"{count} {pos}" for pos, count in roster_requirements.items() if count > 0]
  roster_requirements_summary = (', '.join(req_parts[:-1]) + ' and ' + req_parts[-1]) if len(req_parts) > 1 else (req_parts[0] if req_parts else 'no players')
  if stack_min:
    roster_requirements_summary += f", with at least {stack_min} WR/TE from the QB's own team"
  if single:
    roster_requirements_summary = (f"1 MVP ({nfl_fantasy.SINGLE_GAME_MVP_POINTS_MULT:g}x points, "
                                   f"{mvp_salary_mult:g}x salary) and {nfl_fantasy.SINGLE_GAME_FLEX} AnyFLEX "
                                   f"(QB/RB/WR/TE/DST), from both teams")

  methodology = nfl_fantasy.methodology_context(salary_cap, roster_requirements, stack_min, None,
                                                sim_enabled=True, objective='sim_median')
  if single:
    methodology['single_game'] = {'mvp_points': nfl_fantasy.SINGLE_GAME_MVP_POINTS_MULT, 'mvp_salary': mvp_salary_mult,
                                  'flex': nfl_fantasy.SINGLE_GAME_FLEX, 'band': nfl_fantasy.SINGLE_GAME_SALARY_BAND,
                                  'exponent': nfl_fantasy.SINGLE_GAME_SALARY_EXPONENT}
  resp = make_response(render_template('nfl_lineup.html', week_ctx=week_ctx, subnav_sport='NFL',
                         all_games=all_games, games_by_slot=games_by_slot, selected_ids=selected_ids,
                         pool=pool, usable_count=len(usable), builds=builds, in_balanced=in_balanced,
                         locks=lock_ids, bans=bans, stacks=stacks[:4], recap=recap, target=target,
                         ladder=ladder, use_adj=use_adj, damping=damping,
                         fmt=fmt, single=single, mvp_salary_mult=mvp_salary_mult,
                         fd_info=fd_info, fdmsg=request.args.get('fdmsg'),
                         fd_slates=[{'id': sid, 'players': len(rows), 'games': sorted({r['game'] for r in rows})}
                                    for sid, rows in fd_slates.items()],
                         single_game={'band': nfl_fantasy.SINGLE_GAME_SALARY_BAND,
                                      'exponent': nfl_fantasy.SINGLE_GAME_SALARY_EXPONENT,
                                      'mvp_points': nfl_fantasy.SINGLE_GAME_MVP_POINTS_MULT,
                                      'flex': nfl_fantasy.SINGLE_GAME_FLEX},
                         salary_cap=salary_cap, roster_requirements=roster_requirements, stack_min=stack_min,
                         roster_requirements_summary=roster_requirements_summary,
                         methodology=methodology))
  return _set_last_sport_cookie(resp, 'NFL')

@app.route('/nfl/lineup/fd-upload', methods=['POST'])
def nfl_fd_upload():
  """Stores a FanDuel players-list CSV for the Lab week it came from.
  Re-uploading the same slate replaces it (prices can move before lock)."""
  season = request.form.get('season', type=int)
  week = request.form.get('week', type=int)
  back = request.form.get('back') or ''
  if not back.startswith('/') or back.startswith('//'):
    back = url_for('nfl_lineup', week=week)

  def _back(msg):
    sep = '&' if '?' in back else '?'
    return redirect(back.split('#')[0] + sep + urlencode({'fdmsg': msg}) + '#fd-prices')
  f = request.files.get('csv')
  if not (season and week and f):
    return _back('Pick a FanDuel players-list CSV to upload.')
  try:
    slate_id, rows = nfl_fd_salaries.parse_players_list(f.read().decode('utf-8', errors='replace'))
  except ValueError as e:
    return _back(str(e))
  NflFdSalary.query.filter_by(slate_id=slate_id).delete()
  for r in rows:
    db.session.add(NflFdSalary(season=season, week=week, slate_id=slate_id, fd_id=r['fd_id'], name=r['name'],
                               norm_name=r['norm'], position=r['position'], team=r['team'], game=r['game'],
                               salary=r['salary'], fppg=r['fppg'], roster_position=r['roster_position'][:40],
                               injury=r['injury']))
  db.session.commit()
  games = sorted({r['game'] for r in rows})
  return _back(f"Loaded FanDuel prices: {len(rows)} players, {len(games)} game{'s' if len(games) != 1 else ''} "
               f"({', '.join(games[:4])}{'…' if len(games) > 4 else ''}).")


@app.route('/nfl/lineup/fd-delete', methods=['POST'])
def nfl_fd_delete():
  slate_id = request.form.get('slate_id', '')
  NflFdSalary.query.filter_by(slate_id=slate_id).delete()
  db.session.commit()
  back = request.form.get('back') or ''
  return redirect(back if back.startswith('/') and not back.startswith('//') else url_for('nfl_lineup'))


def _nfl_fd_slates(season, week):
  """{slate_id: [rows]} of every FanDuel upload for this Lab week."""
  slates = defaultdict(list)
  for r in NflFdSalary.query.filter_by(season=season, week=week).all():
    slates[r.slate_id].append(r.as_row())
  return dict(slates)


NFL_SIM_CARD_SLOTS = [('QB', 'QB'), ('RB', 'RB1'), ('RB', 'RB2'), ('WR', 'WR1'), ('WR', 'WR2'), ('WR', 'WR3'), ('TE', 'TE'),
                       ('DST', 'DST')]

def _nfl_sim_card_starters(players):
  """players: one side's list of per-player sim-result dicts (same shape
  get_sim_results_db() returns). Returns an ordered list matching
  NFL_SIM_CARD_SLOTS — [{'slot': 'RB1', 'player': {...} or None}, ...] —
  the top `n`th-ranked (by sim_median) player at each position, for the
  compact starters row on each /nfl/simulations card. A position with
  fewer stored players than slots (e.g. a team the background job only
  found one usable TE for) gets `None` for the missing slot rather than
  an error — same "a real gap beats a wrong guess" convention as the rest
  of this app; the template just renders a dash for it."""
  by_pos = defaultdict(list)
  for p in players:
    by_pos[p['position']].append(p)
  for lst in by_pos.values():
    lst.sort(key=lambda p: -p['sim_median'])
  taken = defaultdict(int)
  starters = []
  for pos, slot in NFL_SIM_CARD_SLOTS:
    idx = taken[pos]
    taken[pos] += 1
    pool = by_pos.get(pos, [])
    starters.append({'slot': slot, 'player': pool[idx] if idx < len(pool) else None})
  return starters

# Ordered (field, short label) pairs for the predicted-vs-actual box-score
# stat line /nfl/simulations shows under each player's name — see
# nfl_game_simulator.simulate_matchup()'s 'sim_stats' output for where the
# field names (passingYards, rushingTouchdowns, ...) come from. Order
# matters here (passing before rushing before receiving, yards before
# touchdowns) since _nfl_sim_stat_compare() renders them in this sequence.
NFL_SIM_STAT_LABELS = [
  ('passingYards', 'py'), ('passingTouchdowns', 'pTD'), ('interceptions', 'INT'),
  ('rushingYards', 'ry'), ('rushingTouchdowns', 'rTD'),
  ('receivingYards', 'recy'), ('receptions', 'rec'), ('receivingTouchdowns', 'recTD'),
]

def _nfl_sim_stat_compare(row):
  """Sets row['stat_compare'] to an ordered [{'label', 'pred', 'actual'}]
  list for whichever NFL_SIM_STAT_LABELS fields this player's own
  'sim_stats' (nfl_game_simulator's predicted per-category median)
  actually covers — a pure receiver's row never gets a 'ry'/'rTD' entry,
  since sim_stats itself never has rushing fields for a player the
  simulator never had rush the ball in any draw. 'actual' is None (not 0)
  until _attach_actual_to_nfl_sim_game() has filled in row['actual_stats']
  for a Final game with an ingested box score — same "a real gap beats a
  wrong guess" convention used everywhere else here. No-op (leaves
  'stat_compare' unset) for a DST_* row or one with no sim_stats at all."""
  sim_stats = row.get('sim_stats')
  if not sim_stats:
    return
  actual_stats = row.get('actual_stats') or {}
  compare = []
  for field, label in NFL_SIM_STAT_LABELS:
    if field not in sim_stats:
      continue
    actual_value = actual_stats.get(field)
    compare.append({
      'label': label,
      'pred': round(sim_stats[field], 1),
      'actual': round(nfl_fantasy._num(actual_value), 1) if actual_value is not None else None,
    })
  row['stat_compare'] = compare

def _attach_actual_to_nfl_sim_game(g, home_rows, away_rows):
  """Mutates `g` (adds 'actual_home_score'/'actual_away_score' when known)
  and every row in home_rows/away_rows (adds 'actual' fantasy points and
  'actual_stats' — the real flattened box-score categories, same field
  names as each row's own 'sim_stats' median — so the template can show
  predicted vs. real side by side) in place. No-op (every added field left
  unset) for a game that isn't 'Final' yet, or one whose box score hasn't
  been ingested into PlayerGameStat yet (the nightly stats self-heal job
  usually has it by the time a past week's page is viewed, but this is a
  live request, not a guarantee) — same "a real gap beats a wrong guess"
  convention as the rest of this app: no row claims a 0 it doesn't
  actually know. Always sets 'actual_home_score'/'actual_away_score' to at
  least None (never leaves the key missing) — the template's own `is not
  none` guard needs a real None there, not Jinja's Undefined, which
  compares unequal to None and would make the guard pass with nothing to
  show."""
  g['actual_home_score'] = g.get('actual_home_score')
  g['actual_away_score'] = g.get('actual_away_score')
  if g.get('status') != 'Final':
    return
  score = nfl_stats_db.get_actual_game_score_db(g['game_id'])
  if score:
    g['actual_home_score'] = score['home_score']
    g['actual_away_score'] = score['away_score']

  boxscore = nfl_stats_db.get_game_boxscore_db(g['game_id'])
  home_id, away_id = g['home'].get('id'), g['away'].get('id')
  sides = ((home_id, away_id, home_rows, score.get('away_score') if score else None),
           (away_id, home_id, away_rows, score.get('home_score') if score else None))
  for team_id, opponent_id, rows, points_allowed in sides:
    box_rows = boxscore.get(team_id, [])
    if not box_rows:
      continue  # box score not ingested yet for this team — leave 'actual' unset, not a false 0
    actual_by_id = {r['id']: (r.get('categories') or {}) for r in box_rows}
    dst_agg = nfl_fantasy.aggregate_dst_game(box_rows)
    for row in rows:
      pid = row['player_id']
      if pid.startswith('DST_'):
        if points_allowed is not None:
          row['actual'] = nfl_fantasy.compute_dst_fantasy_points(points_allowed, dst_agg)
        continue
      cats = actual_by_id.get(pid)
      row['actual'] = nfl_fantasy.compute_fantasy_points(cats) if cats is not None else 0.0
      if cats:
        flat = {}
        for group in cats.values():
          if isinstance(group, dict):
            flat.update(group)
        row['actual_stats'] = flat

def _start_sit_call(conf):
  """Confidence -> (label, tone) for a start/sit call. Thresholds are on the
  calibrated P(starter outscores the best bench option)."""
  if conf is None:
    return None, 'neutral'
  if conf >= 0.75:
    return 'Clear start', 'good'
  if conf >= 0.6:
    return 'Lean start', 'good'
  if conf >= 0.55:
    return 'Slight lean', 'neutral'
  return 'Coin flip', 'warn'


def _start_sit_weather(players):
  """{(home abbr, kickoff_ms): kickoff weather} for every game these
  players are in (nfl_weather.game_weather), one forecast per stadium,
  fetched in parallel on a cold cache."""
  games = {(p.get('team') if p.get('home') else p.get('opp'), p.get('kickoff_ms'))
           for p in players if p.get('kickoff_ms') and p.get('opp') and not p.get('bye')}
  games = [g for g in games if g[0]]
  if not games:
    return {}
  def one(g):
    return g, nfl_weather.game_weather(g[0], datetime.fromtimestamp(g[1] / 1000, timezone.utc))
  with ThreadPoolExecutor(max_workers=8) as pool:
    return dict(pool.map(one, games))


_nfl_usage_cache = {'data': None, 'ts': 0, 'season': None}


def _nfl_season_usage(season):
  """nfl_stats_db.get_season_usage_db(), cached 20 min like the defense
  profile (it only changes as games go final)."""
  cache = _nfl_usage_cache
  if cache['data'] is None or cache['season'] != season or time.time() - cache['ts'] > 1200:
    cache['data'], cache['ts'], cache['season'] = nfl_stats_db.get_season_usage_db(season), time.time(), season
  return cache['data']


def _usage_text(pos, team, u, lead=None):
  """How a player has been used lately, one sentence for the player card,
  from nfl_stats_db.usage_summary(); `lead` (name, carry share) is the
  teammate with the most carries over the same games, named when he out-
  carried this back. Context only: ESPN's projection already follows usage
  (project_teammate_out_backtest)."""
  r, s = u.get('recent'), u.get('season')
  if not r or pos not in ('QB', 'RB', 'WR', 'TE'):
    return None
  n = r['games']
  window = 'his last game' if n == 1 else f'his last {n} games'
  full = s['games'] == n          # the recent window is his whole season
  pct = lambda v: f'{round(v * 100)}%'
  if pos == 'QB':
    if not r['pass_att']:
      return None
    a, c = r['pass_att'] / n, r['rush_att'] / n
    text = f"{a:.0f} passes and {c:.0f} runs a game over {window}"
    if not full:
      text += f" (season {s['pass_att'] / s['games']:.0f} and {s['rush_att'] / s['games']:.0f})"
    return text + (f", {r['rz_rush']} of the runs inside the 20." if r['rz_rush'] else '.')
  if pos == 'RB' and r['rush_share']:
    text = f"{pct(r['rush_share'])} of {team} carries and {pct(r['tgt_share'] or 0)} of targets in {window}"
    if not full:
      text += f" (season {pct(s['rush_share'] or 0)} and {pct(s['tgt_share'] or 0)})"
    text += f", with {r['rz_rush']} carr{'y' if r['rz_rush'] == 1 else 'ies'} inside the 20."
    if lead and lead[1] > r['rush_share']:
      text += f" {lead[0]} had {pct(lead[1])} of the carries."
    return text
  if not r['tgt_share']:
    return None
  text = f"{pct(r['tgt_share'])} of {team} targets in {window}"
  if not full:
    text += f" (season {pct(s['tgt_share'] or 0)})"
  return text + f", with {r['deep_tgt']} deep and {r['rz_tgt']} inside the 20."


def _line_text(team, line):
  """The DraftKings line from one team's side, for the player card."""
  sp, total, imp = line['spread'], line['total'], line['implied']
  side = "in a pick'em" if not sp else f"as {abs(sp):g}-point {'favorites' if sp < 0 else 'underdogs'}"
  return f"DraftKings has {team} scoring {imp:.1f} {side} (total {total:g})."


def _market_text(p):
  """The DraftKings-vs-ESPN adjustment on a QB or D/ST, appended to the
  card's Line row (espn_fantasy._market_adj)."""
  if not p.get('market') or abs(p.get('market_adj') or 0) < 0.05:
    return ''
  dk, es = p['market']
  team = p.get('team') if p['position'] == 'QB' else p.get('opp')
  who = 'QBs' if p['position'] == 'QB' else 'defenses'
  return (f" ESPN has {team} at {es:.1f}; {who} have tracked DraftKings' number better this season, "
          f"so {p['market_adj']:+.1f} to ESPN's {p['espn_proj']:.1f}.")


_PROP_LABELS = {'pyd': ('pass yds', 0), 'int': ('INT', 1), 'ryd': ('rush yds', 0), 'wyd': ('rec yds', 0),
                'rec': ('catches', 1)}


def _props_text(p):
  """The card's Props row: DraftKings' player lines next to ESPN's projected
  stats, and what moving toward them did (espn_fantasy._props_adj)."""
  if not p.get('props'):
    return None
  parts = []
  for k, line, es in p['props']:
    label, dec = _PROP_LABELS[k]
    parts.append(f"{line:g} {label} (ESPN {es:.{dec}f})")
  adj = p.get('props_adj') or 0
  tail = (f" These lines have beaten ESPN's stat projections this season, so {adj:+.1f} to ESPN's {p['espn_proj']:.1f}."
          if abs(adj) >= 0.05 else " That's in line with ESPN, so no change.")
  return 'DraftKings: ' + ', '.join(parts) + '.' + tail


def _game_time_note(c, b=lambda s: s):
  """{'flag', 'tone', 'text', 'kind', 'act_by_ms'} for one
  espn_fantasy.game_time_calls entry. `b` wraps player names (Discord bold,
  <b> on the page). kind 'move' and 'risk' ask for something before
  act_by_ms; 'covered' is information only."""
  import espn_fantasy
  p, slot = c['player'], espn_fantasy.SLOT_LABELS
  when = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).astimezone(_ET).strftime('%a %-I:%M %p')
  named = {x['id']: x for x in (p, c['cover'], c['via'], c['move'], c['move_cover'], c['safer']) if x}.values()
  surnames = [x['name'].split(' ')[-1] for x in named]
  # Last names, unless two players in the note share one.
  last = lambda x: x['name'] if surnames.count(x['name'].split(' ')[-1]) > 1 else x['name'].split(' ')[-1]
  who = lambda x: f"{b(x['name'])} ({x['position']}, {when(x['kickoff_ms'])})"
  text = (f"{b(p['name'])} is {'questionable' if p['injury'] == 'QUESTIONABLE' else 'doubtful'}; "
          f"inactives come out {when(c['news_ms'])}.")
  if c['move']:
    x = c['move']
    text += (f" Before {when(c['move_by_ms'])}, put {last(p)} at {slot[c['move_slot']]} and {b(x['name'])} at "
             f"{slot[c['slot']]}, so {who(c['move_cover'])} can still step in if {last(p)} sits.")
    return {'flag': 'Game-time', 'tone': 'gold', 'text': text, 'kind': 'move', 'act_by_ms': c['move_by_ms']}
  if c['cover']:
    via = c['via']
    text += (f" If {last(p)} sits, move {b(via['name'])} to {slot[c['slot']]} and start {who(c['cover'])} at {slot[c['via_slot']]}."
             if via else f" If {last(p)} sits, start {who(c['cover'])}.")
    return {'flag': 'Game-time', 'tone': 'navy', 'text': text, 'kind': 'covered', 'act_by_ms': c['news_ms']}
  text += f" Nobody on your bench plays late enough to replace {last(p)}."
  text += (f" Questionable players played {c['rate']:.0%} of the time this season, so {last(p)} is worth about {c['ev']:.1f} points"
           if p['injury'] == 'QUESTIONABLE' else f" Doubtful players almost never play, so {last(p)} is worth about {c['ev']:.1f} points")
  s = c['safer']
  if s:
    text += f", less than {b(s['name'])}'s {s['eff_proj']:.1f}. Starting {last(s)} is the safer play."
    act_by = min(p['kickoff_ms'], s['kickoff_ms'] or p['kickoff_ms'])
  else:
    text += ", still more than anyone you could start instead. A late-game free agent on your bench would be insurance."
    act_by = c['news_ms']
  return {'flag': 'No backup', 'tone': 'red', 'text': text, 'kind': 'risk', 'act_by_ms': act_by}


@app.route('/nfl/start-sit')
def nfl_start_sit():
  """Start/sit for the user's own ESPN leagues (espn_fantasy.py): best legal
  lineup, the swaps to get there, how sure each call is, injuries, byes, our
  defense-vs-position matchup grade and the latest news per player."""
  import espn_fantasy
  season, _ = nfl_api.get_current_week()
  cfg = espn_fantasy.config()
  week, leagues, error = None, [], None
  if cfg['leagues']:
    try:
      week, leagues = espn_fantasy.load_all(season, request.args.get('week', type=int))
    except espn_fantasy.LeagueError as e:
      error = str(e)

  players = [p for lg in leagues if not lg.get('error') for p in lg['players']]
  # Free agents shown as pickups or best-available get the same context.
  seen = {id(p) for p in players}
  for lg in leagues:
    for f in [x['player'] for x in lg.get('pickups', [])] + [f for _, fs in lg.get('available', []) for f in fs]:
      if id(f) not in seen:
        seen.add(id(f))
        players.append(f)
      f['waiver_at'] = (datetime.fromtimestamp(f['waiver_ms'] / 1000, timezone.utc).astimezone(_ET)
                        if f.get('waiver_ms') else None)
    # The opponent's starters (and anyone they'd bring in) on the matchup section.
    sc = (lg.get('opponent') or {}).get('scout') or {}
    for p in [b['theirs'] for b in sc.get('battles', []) if b['theirs']] + [h['in'] for h in sc.get('holes', []) if h['in']]:
      if id(p) not in seen:
        seen.add(id(p))
        players.append(p)
  profile = _nfl_league_defense_profile(season) if players else {}
  since = (datetime.now(timezone.utc) - timedelta(days=7)).strftime('%Y-%m-%d')
  news = defaultdict(list)
  ids = {str(p['id']) for p in players}
  if ids:
    for n in (NewsSentiment.query.filter(NewsSentiment.sport == 'NFL', NewsSentiment.player_id.in_(ids),
                                         NewsSentiment.published_at >= since)
              .order_by(NewsSentiment.published_at.desc()).all()):
      # The feed tags every player an article mentions anywhere; only keep
      # headlines that are actually about this player.
      last = (n.player_name or '').replace(' Jr.', '').replace(' III', '').replace(' II', '').split(' ')[-1]
      if last and last.lower() in (n.headline or '').lower() and len(news[n.player_id]) < 3:
        news[n.player_id].append(n)
  wx_by_game = _start_sit_weather(players)
  usage = _nfl_season_usage(season) if players else {}
  lines = {}
  if players and week:
    try:
      lines = _nfl_game_lines(nfl_api.build_week_games_light(week, season)['games'])
    except Exception:
      app.logger.exception('start/sit: game lines unavailable')
  cards = {}
  for p in players:
    wx = wx_by_game.get((p.get('team') if p.get('home') else p.get('opp'), p.get('kickoff_ms')))
    p['wx'] = wx
    p['wx_chip'] = nfl_weather.label(wx) if wx and not wx.get('dome') else None
    p['rain_pts'] = nfl_weather.rain_points(p['position'], wx) if wx and not wx.get('dome') else 0.0
    p['wx_text'] = 'Indoors.' if wx and wx.get('dome') else nfl_weather.describe(wx)
    p['matchup'] = (_nfl_build_matchup_card(profile, str(p['opp_id']), p['position'])
                    if p['opp_id'] and p['position'] in ('QB', 'RB', 'WR', 'TE') else None)
    p['news_all'] = news.get(str(p['id']), [])
    p['news'] = p['news_all'][0] if p['news_all'] else None
    p['kickoff'] = (datetime.fromtimestamp(p['kickoff_ms'] / 1000, timezone.utc).astimezone(_ET)
                    if p['kickoff_ms'] else None)
    m = p['matchup']
    line_team = p.get('opp') if p['position'] == 'D/ST' else p.get('team')   # a defense cares about the other side's number
    if m:
      pct = round(m['pct'])
      rank, side = (m['rank'], 'fewest') if pct < 0 else (m['total'] + 1 - m['rank'], 'most')
      rank_label = f"{rank}{'th' if 11 <= rank % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th')}"
      p['matchup_text'] = (
        f"{p.get('opp')} allows {abs(pct)}% {'fewer' if pct < 0 else 'more'} fantasy points to {m['bucket_label']} "
        f"than average ({rank_label} {side}). "
        + (f"F matchups have cost {p['position']}s points ESPN doesn't see: {p['matchup_adj']:+.1f} "
           f"to ESPN's {p['espn_proj']:.1f}."
           if p.get('matchup_adj') else "ESPN's projection already accounts for matchups like this, so it isn't changed."))
    # Everything the tap-to-open player card shows, embedded in the page so it opens instantly.
    cards[str(p['id'])] = {
      'name': p['name'], 'pos': p['position'], 'team': p.get('team'), 'opp': p.get('opp'), 'home': p.get('home'),
      'kickoff': p['kickoff'].strftime('%a %-I:%M %p') if p['kickoff'] else None,
      'injury': p.get('injury_label'), 'out': p.get('out'), 'bye': p.get('bye'),
      'proj': round(p['eff_proj'], 1), 'lo': p.get('lo'), 'hi': p.get('hi'),
      'espn_proj': p.get('espn_proj'), 'matchup_adj': p.get('matchup_adj') or None,
      'game': p.get('game_label') if p.get('game_state') in ('in', 'post') else None,
      'actual': p.get('actual') if p.get('game_state') in ('in', 'post') else None,
      'weekly': [[w, round(v, 1), (p.get('opps') or {}).get(w)] for w, v in sorted((p.get('weekly') or {}).items())],
      'history': p.get('history') or [],
      'owned': p.get('owned'), 'owned_change': p.get('owned_change'),
      'usage': (_usage_text(p['position'], p.get('team'),
                            nfl_stats_db.usage_summary(usage['players'].get(str(p['id']), [])),
                            nfl_stats_db.top_teammate(usage, p['id']) if p['position'] == 'RB' else None)
                if usage and p['id'] and int(p['id']) > 0 else None),
      'line': (_line_text(line_team, lines[line_team]) + _market_text(p)) if line_team in lines and not p.get('bye') else None,
      'props': _props_text(p),
      'weather': p['wx_text'],
      'rain_pts': p['rain_pts'] or None,
      'matchup': {'grade': m['grade'], 'tone': m['tone'], 'text': p['matchup_text']} if m else None,
      'news': [{'headline': n.headline, 'url': n.url, 'when': n.published_at.strftime('%a %b %-d') if n.published_at else ''}
               for n in p['news_all']],
      'espn': espn_fantasy.PLAYER_URL.format(id=p['id']) if p['id'] and int(p['id']) > 0 else None,
    }
  for lg in leagues:
    for r in lg.get('rows', []):
      r['call'], r['tone'] = _start_sit_call(r.get('conf'))
    for s in lg.get('swaps', []):
      i, o = s['in'], s['out']
      if o and o['out']:
        s['flag'], s['tone'] = ('Bye', 'red') if o['bye'] else ('Out', 'red')
        s['why'] = f"{o['name']} is {'on bye' if o['bye'] else 'ruled out'}. Anyone beats zero."
      elif not i:
        s['flag'], s['tone'], s['why'] = 'Bench', 'navy', 'Nobody on your bench can fill this slot: check waivers.'
      elif s['conf'] is not None and s['conf'] < 0.55:
        s['flag'], s['tone'], s['why'] = 'Coin flip', 'gold', 'Nearly identical ranges. Either choice is fine.'
        # Rain is the one game factor ESPN's projection misses (nfl_weather.py):
        # it breaks a tie, it never overrides a real projection gap.
        if o and (i.get('rain_pts') or 0) - (o.get('rain_pts') or 0) <= -0.5:
          s['flag'], s['why'] = 'Coin flip, rain', (f"Nearly identical ranges, but {i['name'].split(' ')[-1]}'s game has rain "
                                                     f"in the forecast (about {i['rain_pts']:+.1f} pts), so keeping {o['name']} is the slight lean.")
        elif o and (o.get('rain_pts') or 0) - (i.get('rain_pts') or 0) <= -0.5:
          s['why'] = (f"Nearly identical ranges, and {o['name'].split(' ')[-1]}'s game has rain in the forecast "
                      f"(about {o['rain_pts']:+.1f} pts), which tips it to {i['name']}.")
      else:
        s['flag'], s['tone'] = ('Clear call', 'navy') if (s['conf'] or 0) >= 0.75 else ('Lean', 'navy')
        why = f"{i['name']} projects {s['gain']:.1f} more points"
        # Only an F grade for a QB/WR has moved real results off ESPN's
        # projection (NFL_MATCHUP_ADJ), so only that gets cited as a reason.
        hit = [f"{x['matchup_adj']:+.1f} for {x['name'].split(' ')[-1]}'s F matchup"
               for x in (i, o) if x and x.get('matchup_adj')]
        # Prop lines too, when they moved someone enough to matter.
        hit += [f"{x['props_adj']:+.1f} from {x['name'].split(' ')[-1]}'s DraftKings lines"
                for x in (i, o) if x and abs(x.get('props_adj') or 0) >= 0.5]
        if hit:
          why += ', counting ' + ' and '.join(hit)
        s['why'] = why + '.'
    if not lg.get('error'):
      # Names are escaped as they're wrapped; the rest of the sentence is ours.
      lg['game_time_notes'] = [dict(n, text=Markup(n['text'])) for n in
                               (_game_time_note(c, lambda s: Markup('<b>%s</b>') % s) for c in lg.get('game_time', []))]
      gone = [s['out'] for s in lg['swaps'] if s['out'] and s['out']['out']]
      gain = lg['proj_best'] - lg['proj_now']
      bits = []
      if gone:
        bits.append(f"{len(gone)} starter{' is' if len(gone) == 1 else 's are'} out or on bye.")
      if gain >= 0.1:
        bits.append(f"These swaps add {gain:.1f} projected points.")
      n_gt = len(lg['game_time_notes'])
      if n_gt:
        bits.append(f"{n_gt} game-time decision{'s' if n_gt != 1 else ''}.")
      lg['summary'] = ' '.join(bits) or 'Every starter is the best option you have.'
      kicks = [p['kickoff'] for p in lg['starters_best'] if p.get('kickoff') and not p['locked']]
      lg['next_kick'] = min(kicks) if kicks else None

  final = max([lg['weeks'][-1] for lg in leagues if lg.get('weeks')] or [week or 18])
  return render_template('nfl_start_sit.html', configured=bool(cfg['leagues']), leagues=leagues,
                         week=week, season=season, error=error, cards=cards, final_week=final,
                         any_live=any((lg.get('opponent') or {}).get('live') for lg in leagues))


_BEARS_CACHE = {'ts': 0, 'data': None}


@app.route('/api/bears')
def api_bears():
  """The Bears card on Today: record, last result, and the next (or live)
  game with our model's win chance when we've stored one. ESPN's team
  schedule, cached 60s while a game is live and 10 minutes otherwise."""
  now = time.time()
  cached = _BEARS_CACHE['data']
  ttl = 60 if cached and (cached.get('game') or {}).get('state') == 'in' else 600
  if cached and now - _BEARS_CACHE['ts'] < ttl:
    return jsonify(cached)
  import shared_cache
  shared = shared_cache.get('bears_card', 600)
  if shared and (shared.get('game') or {}).get('state') == 'in':
    shared = shared_cache.get('bears_card', 60)   # live game: keep it to a minute
  if shared:
    _BEARS_CACHE.update(ts=now, data=shared)
    return jsonify(shared)
  import requests as _req
  try:
    d = _req.get('https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/chi/schedule', timeout=10).json()
  except Exception:
    return jsonify(cached or {})
  team = d.get('team') or {}

  def score(x):
    v = x.get('score')
    return (v or {}).get('displayValue') if isinstance(v, dict) else v

  last, game = None, None
  for e in d.get('events', []):
    c = (e.get('competitions') or [{}])[0]
    st = (c.get('status') or {}).get('type') or {}
    us = next((x for x in c.get('competitors', []) if (x.get('team') or {}).get('abbreviation') == 'CHI'), None)
    them = next((x for x in c.get('competitors', []) if x is not us), None)
    if not us or not them:
      continue
    row = {'id': e.get('id'), 'date': e.get('date'), 'state': st.get('state'), 'detail': st.get('shortDetail'),
           'home': us.get('homeAway') == 'home', 'opp': (them.get('team') or {}).get('abbreviation'),
           'opp_name': (them.get('team') or {}).get('displayName'),
           'opp_logo': f"https://a.espncdn.com/i/teamlogos/nfl/500/{((them.get('team') or {}).get('abbreviation') or '').lower()}.png",
           'us': score(us), 'them': score(them), 'won': us.get('winner'),
           'href': url_for('nfl_game_detail_page', game_id=e.get('id'))}
    if st.get('state') == 'post':
      last = row
    elif game is None:
      game = row
  if game and game['date']:
    try:
      kick = datetime.fromisoformat(game['date'].replace('Z', '+00:00')).astimezone(_ET)
      game['kickoff'] = kick.strftime('%a %b %-d · %-I:%M %p')
      pred = (GamePrediction.query.filter_by(sport='NFL', game_date=kick.strftime('%Y-%m-%d'))
              .filter((GamePrediction.home_team == 'Chicago Bears') | (GamePrediction.away_team == 'Chicago Bears'))
              .first())
      if pred and pred.home_prob is not None:
        game['win_prob'] = round(100 * (pred.home_prob if pred.home_team == 'Chicago Bears' else 1 - pred.home_prob))
    except ValueError:
      pass
  data = {'record': team.get('recordSummary'), 'standing': team.get('standingSummary'),
          'logo': 'https://a.espncdn.com/i/teamlogos/nfl/500/chi.png', 'last': last, 'game': game}
  _BEARS_CACHE.update(ts=now, data=data)
  shared_cache.put('bears_card', data)
  return jsonify(data)


@app.route('/api/fantasy/summary')
def api_fantasy_summary():
  """One line per ESPN team for Today's fantasy strip. Shares Start/Sit's
  2-minute league cache, so opening one after the other costs nothing."""
  import espn_fantasy
  if not espn_fantasy.config()['leagues']:
    return jsonify({'configured': False, 'teams': []})
  season, _ = nfl_api.get_current_week()
  try:
    week, leagues = espn_fantasy.load_all(season)
  except espn_fantasy.LeagueError as e:
    return jsonify({'configured': True, 'error': str(e), 'teams': []})
  teams = []
  for lg in leagues:
    if lg.get('error'):
      teams.append({'key': lg['key'], 'error': lg['error']})
      continue
    o = lg.get('opponent') or {}
    teams.append({
      'key': lg['key'], 'team': lg['team_name'], 'league': lg['name'], 'opp': o.get('name'),
      'live': o.get('live', False), 'started': o.get('started', False),
      'my_score': o.get('my_score'), 'opp_score': o.get('opp_score'),
      'my_proj': o.get('my_proj', lg['proj_best']), 'opp_proj': o.get('proj'),
      'win': round(100 * o['win_now']) if o.get('win_now') is not None else None,
      'win_best': round(100 * o['win_best']) if o.get('win_best') is not None else None,
      'moves': len(lg['swaps']), 'pickups': len(lg.get('pickups') or []),
      'outs': sum(1 for s in lg['swaps'] if s['out'] and s['out']['out']),
    })
  return jsonify({'configured': True, 'week': week, 'teams': teams,
                  'href': url_for('nfl_start_sit')})


@app.route('/api/fantasy/game/<game_id>')
def api_fantasy_game(game_id):
  """The fantasy side of one NFL game for the game page: every fantasy-
  relevant player in it (projection as on Start/Sit, live points and pace,
  and once it's final a breakdown of the miss against ESPN), flagged where
  they're on your roster or your matchup opponent's, plus what the game is
  worth to each of your matchups ('stakes')."""
  import espn_fantasy
  game, season, week = nfl_game_detail.find_game(game_id)
  if not game:
    return jsonify({'players': [], 'stakes': []})
  state = {'Final': 'post', 'Live': 'in'}.get(game.get('status'), 'pre')
  side_of, abbr_of = {}, {}
  for side in ('away', 'home'):
    t = game.get(side) or {}
    if t.get('id') is not None:
      side_of[int(t['id'])], abbr_of[int(t['id'])] = side, t.get('abbr')
  try:
    pool = espn_fantasy.game_players(season, week, side_of, live=state == 'in')
  except espn_fantasy.LeagueError:
    pool = []
  leagues = []
  if espn_fantasy.config()['leagues']:
    try:
      _, leagues = espn_fantasy.load_all(season, week, pickups=False)
    except espn_fantasy.LeagueError:
      leagues = []

  players = {p['id']: p for p in pool}
  tags, stakes = {}, []
  for lg in leagues:
    if lg.get('error'):
      continue
    opp = lg.get('opponent') or {}
    sides = (('you', lg['players'], {p['id'] for p in lg['starters_now']}),
             ('opp', opp.get('players') or [], set(opp.get('starter_ids') or [])))
    stake = {'league': lg['name'], 'team': lg['team_name'], 'opp': opp.get('name'), 'you': [], 'opp_players': []}
    for who, roster, starters in sides:
      for p in roster:
        if p.get('pro_team_id') not in side_of:
          continue
        players.setdefault(p['id'], p)      # a deep backup the pool left out
        tags.setdefault(p['id'], []).append({'who': who, 'league': lg['name'], 'starting': p['id'] in starters})
        if p['id'] in starters:
          stake['you' if who == 'you' else 'opp_players'].append(p['id'])
    if stake['you'] or stake['opp_players']:
      stakes.append(stake)

  out = []
  for p in players.values():
    if p['position'] not in ('QB', 'RB', 'WR', 'TE', 'K', 'D/ST'):
      continue
    actual = p.get('actual')
    if p['id'] not in tags and (p['out'] or max(p.get('eff_proj') or 0, actual or 0) < 2):
      continue
    why = None
    if state == 'post' and actual is not None and p.get('proj_stats') and p.get('act_stats'):
      kicks = _nfl_kicking_context(game_id, p['pro_team_id']) if p['position'] == 'K' else None
      why = espn_fantasy.miss_breakdown(p['position'], p['proj_stats'], p['act_stats'], p.get('espn_proj') or 0.0,
                                        actual, kicks, abbr_of.get(p['pro_team_id']))
    out.append({'id': p['id'], 'name': p['name'], 'pos': p['position'], 'team': abbr_of.get(p['pro_team_id']),
                'side': side_of.get(p['pro_team_id']), 'proj': p.get('proj'), 'espn_proj': p.get('espn_proj'),
                'lo': p.get('lo'), 'hi': p.get('hi'), 'actual': actual if state != 'pre' else None,
                'finish': p.get('live_pts') if state == 'in' else None,
                'injury': p.get('injury_label'), 'out': p['out'], 'why': why, 'tags': tags.get(p['id'], [])})
  key = (lambda x: -(x['actual'] or 0)) if state != 'pre' else (lambda x: -(x['proj'] or 0))
  out.sort(key=key)
  by_id = {x['id']: x for x in out}
  for st in stakes:
    for k in ('you', 'opp_players'):
      st[k] = [by_id[i] for i in st[k] if i in by_id]
  return jsonify({'state': state, 'players': out, 'stakes': stakes, 'href': url_for('nfl_start_sit')})


@app.route('/nfl/simulations')
def nfl_simulations_page():
  """Shows this week's stored game-simulation results (NflSimResult/
  NflSimGame) — written by a daily background job (_simulate_nfl_week(),
  app.py's own cron registration), never computed here. See
  nfl_game_simulator.py's module docstring for what the simulation does
  (resamples real historical plays drive-by-drive, team-conditioned by
  offense/defense grade, correlated player outcomes within each simulated
  game) and doesn't (no live game-clock — the 'quarter' breakdown is an
  approximation by drive order, not real elapsed time; hand-set, not
  backtested, conditioning/4th-down constants), which is why game-level
  win% here shouldn't be read as a real moneyline estimate — see this
  app's actual NFL win-probability model, nfl_model.py, for that.

  Also shows this week's real-vs-simulated accuracy (get_sim_week_
  accuracy_db()) at the top — win-pick accuracy/Brier/score error against
  whichever of this week's games are already Final; naturally empty for a
  week that hasn't been played yet.

  `week` (optional query param): same pattern as /nfl/lineup; defaults to
  the current week. A week with no stored results yet (the background job
  hasn't run since this week became current, or every game is a bye)
  renders the empty state rather than an error."""
  week = request.args.get('week', type=int)
  week_ctx = nfl_api.build_week_games_light(week)
  season, actual_week = week_ctx['season'], week_ctx['week']

  results_by_game = nfl_stats_db.get_sim_results_db(season, actual_week)
  game_summaries = nfl_stats_db.get_sim_game_summary_db(season, actual_week)
  week_accuracy = nfl_stats_db.get_sim_week_accuracy_db(season, actual_week)
  games = []
  for g in week_ctx['games']:
    teams = results_by_game.get(g['game_id'], {})
    home_rows = teams.get(g['home'].get('id'), [])
    away_rows = teams.get(g['away'].get('id'), [])
    if not home_rows and not away_rows:
      continue
    for row in home_rows + away_rows:
      row.setdefault('actual', None)
      row.setdefault('actual_stats', None)
    _attach_actual_to_nfl_sim_game(g, home_rows, away_rows)
    for row in home_rows + away_rows:
      _nfl_sim_stat_compare(row)
    summary = game_summaries.get(g['game_id'])
    win_pick_correct = None
    if (summary and g.get('actual_home_score') is not None
        and g.get('actual_away_score') is not None):
      picked_home = summary['home_win_pct'] >= summary['away_win_pct']
      real_home_won = g['actual_home_score'] > g['actual_away_score']
      win_pick_correct = picked_home == real_home_won
    games.append({
      **g,
      'home_players': home_rows, 'away_players': away_rows,
      'home_starters': _nfl_sim_card_starters(home_rows),
      'away_starters': _nfl_sim_card_starters(away_rows),
      'summary': summary,
      'win_pick_correct': win_pick_correct,
    })

  resp = make_response(render_template('nfl_simulations.html', subnav_sport='NFL',
                         week_ctx=week_ctx, season=season, week=actual_week, games=games,
                         week_accuracy=week_accuracy))
  return _set_last_sport_cookie(resp, 'NFL')

@app.route('/nfl/simulations/<game_id>')
def nfl_sim_detail_page(game_id):
  """Per-game companion to /nfl/simulations (SIM-HANDOFF.md): outcome
  hero, an agreement table against the real betting model (nfl_model.py)
  and FanDuel, player fantasy-range projections, player-pair correlations,
  and the margin histogram / quarter breakdown — all assembled by
  nfl_sim_detail.build_sim_detail() from whatever the daily sim job
  (NflSimResult/NflSimGame) and nfl_game_detail.py already have real data
  for. Redirects to the list page if this game hasn't been simulated yet
  (same "a real gap beats a wrong guess" convention as the rest of this
  app — no point rendering an empty detail page)."""
  detail = nfl_sim_detail.build_sim_detail(game_id)
  if not detail:
    return redirect(url_for('nfl_simulations_page'))
  return render_template('sim_detail.html', detail=detail, game_id=game_id, subnav_sport='NFL')

@app.route('/nfl/simulations/<game_id>/rerun', methods=['POST'])
def nfl_sim_rerun(game_id):
  """Re-runs just this one matchup's simulation synchronously (the "Re-run
  sim" button) and overwrites its stored NflSimResult/NflSimGame rows,
  rather than the full-week background job — a single matchup at the
  default draw count is a web-request-sized wait, not the minutes a whole
  slate takes (see NflSimResult's class docstring), so this is safe to run
  on a live request instead of needing its own cron job."""
  import nfl_game_simulator
  g, season, week = nfl_game_detail.find_game(game_id)
  if not g:
    return redirect(url_for('nfl_simulations_page'))
  home_id, away_id = g['home'].get('id'), g['away'].get('id')
  sim = nfl_game_simulator.simulate_matchup(home_id, away_id)
  for side, team_id, opponent_id in (('home', home_id, away_id), ('away', away_id, home_id)):
    roster = {p['id']: p for p in nfl_stats_db.get_or_fetch_roster_db(team_id)}
    team_name = g[side].get('name', '')
    results = []
    for player_id, outcome in sim['players'][side].items():
      if player_id.startswith('DST_'):
        name, position = f"{team_name} D/ST", 'DST'
      else:
        info = roster.get(player_id, {})
        name, position = info.get('name'), info.get('position')
      results.append({'player_id': player_id, 'player_name': name, 'position': position,
                       'n_draws': len(outcome['sim']), **outcome})
    nfl_stats_db.persist_sim_results_db(season, week, game_id, team_id, opponent_id, results)
  nfl_stats_db.persist_sim_game_summary_db(season, week, game_id, home_id, away_id, sim['game'])
  return redirect(url_for('nfl_sim_detail_page', game_id=game_id))

# Ordered (field, short label) pairs for the predicted-vs-actual stat line
# /nba/simulations shows under each player's name — NBA counterpart to
# NFL_SIM_STAT_LABELS, just the flat FanDuel NBA categories (no
# passing/rushing/receiving split to order around).
NBA_SIM_STAT_LABELS = [
  ('points', 'pts'), ('rebounds', 'reb'), ('assists', 'ast'), ('steals', 'stl'),
  ('blocks', 'blk'), ('turnovers', 'tov'),
]

NBA_SIM_CARD_STARTER_COUNT = 5  # no roster position data for NBA (see nba_roster_api.get_roster()'s
                                # docstring) — show the top N by sim_median instead of position slots

def _nba_sim_card_starters(players):
  """players: one side's list of per-player sim-result dicts (same shape
  nba_stats_db.get_sim_results_db() returns). Returns the top
  NBA_SIM_CARD_STARTER_COUNT players by sim_median — NBA counterpart to
  _nfl_sim_card_starters(), simpler since there's no position slot to
  fill (no NBA position data anywhere in this app to slot by)."""
  ranked = sorted(players, key=lambda p: -p['sim_median'])
  return ranked[:NBA_SIM_CARD_STARTER_COUNT]

def _nba_sim_stat_compare(row):
  """Sets row['stat_compare'] — NBA counterpart to _nfl_sim_stat_compare(),
  see that function's docstring. Every NBA_SIM_STAT_LABELS field is always
  present in sim_stats here (unlike NFL's position-dependent categories),
  so no field-presence check is needed."""
  sim_stats = row.get('sim_stats')
  if not sim_stats:
    return
  actual_stats = row.get('actual_stats') or {}
  compare = []
  for field, label in NBA_SIM_STAT_LABELS:
    if field not in sim_stats:
      continue
    actual_value = actual_stats.get(field)
    compare.append({
      'label': label,
      'pred': round(sim_stats[field], 1),
      'actual': round(nba_fantasy._num(actual_value), 1) if actual_value is not None else None,
    })
  row['stat_compare'] = compare

def _attach_actual_to_nba_sim_game(g, home_rows, away_rows):
  """Mutates `g` and every row in home_rows/away_rows in place — NBA
  counterpart to _attach_actual_to_nfl_sim_game(), see that function's
  docstring for the full "only ever shows a real gap, never a false 0"
  reasoning. No DST-style synthesized entries here (no basketball
  equivalent — see nba_game_simulator.py's module docstring)."""
  g['actual_home_score'] = g.get('actual_home_score')
  g['actual_away_score'] = g.get('actual_away_score')
  if g.get('status') != 'Final':
    return
  score = nba_stats_db.get_actual_game_score_db(g['game_id'])
  if score:
    g['actual_home_score'] = score['home_score']
    g['actual_away_score'] = score['away_score']

  boxscore = nba_stats_db.get_game_boxscore_db(g['game_id'])
  home_id, away_id = g['home'].get('id'), g['away'].get('id')
  for team_id, rows in ((home_id, home_rows), (away_id, away_rows)):
    box_rows = boxscore.get(team_id, [])
    if not box_rows:
      continue
    actual_by_id = {r['player_id']: r for r in box_rows}
    for row in rows:
      actual = actual_by_id.get(row['player_id'])
      if actual is None:
        row['actual'] = 0.0
        continue
      cats = {'points': actual['points'], 'rebounds': actual['rebounds'], 'assists': actual['assists'],
              'steals': actual['steals'], 'blocks': actual['blocks'], 'turnovers': actual['turnovers']}
      row['actual'] = nba_fantasy.compute_fantasy_points(cats)
      row['actual_stats'] = cats

@app.route('/nba/simulations')
def nba_simulations_page():
  """Shows this slate date's stored game-simulation results (NbaSimResult/
  NbaSimGame) — written by a daily background job (_simulate_nba_slate(),
  see this app's own cron registration below), never computed here.
  NBA counterpart to /nfl/simulations; see nba_game_simulator.py's module
  docstring for what the simulation does (resamples real historical
  period-by-period scoring, team-conditioned by a single points-allowed
  factor, usage-share player attribution) and doesn't (no play-level
  resampling or player correlation the way NFL's drive-based simulator
  has — see that docstring's "Player attribution is usage-share-based"
  section) — win% here shouldn't be read as a real moneyline estimate,
  see this app's actual NBA win-probability model, nba_model.py, for
  that.

  `date` (optional query param, YYYY-MM-DD): defaults to today ET. A date
  with no stored results yet (background job hasn't run yet today, or no
  games that date) renders the empty state rather than an error."""
  target_date = request.args.get('date')
  schedule = nba_api.build_schedule_context(target_date=target_date)
  if not schedule:
    resp = make_response(render_template('nba_simulations.html', subnav_sport='NBA',
                           date=target_date, date_display=None, games=[], slate_accuracy=None))
    return _set_last_sport_cookie(resp, 'NBA')
  day = schedule[0]
  resolved_date = day['date']

  results_by_game = nba_stats_db.get_sim_results_db(resolved_date)
  game_summaries = nba_stats_db.get_sim_game_summary_db(resolved_date)
  slate_accuracy = nba_stats_db.get_sim_slate_accuracy_db(resolved_date)
  games = []
  for g in day['games']:
    teams = results_by_game.get(g['game_id'], {})
    home_rows = teams.get(g['home'].get('id'), [])
    away_rows = teams.get(g['away'].get('id'), [])
    if not home_rows and not away_rows:
      continue
    for row in home_rows + away_rows:
      row.setdefault('actual', None)
      row.setdefault('actual_stats', None)
    _attach_actual_to_nba_sim_game(g, home_rows, away_rows)
    for row in home_rows + away_rows:
      _nba_sim_stat_compare(row)
    summary = game_summaries.get(g['game_id'])
    win_pick_correct = None
    if (summary and g.get('actual_home_score') is not None
        and g.get('actual_away_score') is not None):
      picked_home = summary['home_win_pct'] >= summary['away_win_pct']
      real_home_won = g['actual_home_score'] > g['actual_away_score']
      win_pick_correct = picked_home == real_home_won
    games.append({
      **g,
      'home_players': home_rows, 'away_players': away_rows,
      'home_starters': _nba_sim_card_starters(home_rows),
      'away_starters': _nba_sim_card_starters(away_rows),
      'summary': summary,
      'win_pick_correct': win_pick_correct,
    })

  resp = make_response(render_template('nba_simulations.html', subnav_sport='NBA',
                         date=resolved_date, date_display=day.get('date_display'), games=games,
                         slate_accuracy=slate_accuracy))
  return _set_last_sport_cookie(resp, 'NBA')

NFL_RECAP_OBJECTIVES = [('recommended', 'Projection'), ('sim_median', 'Sim Median'), ('sim_ceiling', 'Sim Ceiling')]

def _nfl_recap_season_summary(weeks):
  """weeks: nfl_recap_page()'s own already-fetched list of nfl_recap.
  get_or_compute_week_recap() dicts — no new DB queries here, pure
  aggregation. Compares the three PREDICTED candidates (not best_possible,
  which by construction is always >= the others and isn't itself a
  prediction to score) against each other and against that week's own
  best_possible ceiling, across every is_feasible week. Returns None if
  no week is feasible yet (season's earliest weeks, before enough rolling
  history exists — see nfl_recap.compute_week_recap()).

  Per objective: 'avg_capture_rate' (mean of actual/best_possible.
  total_actual *100 across weeks where best_possible scored >0 — a week
  with a real best_possible of 0 would divide by zero, not a real
  scenario but guarded anyway) and 'weeks_won' (how many weeks THIS
  objective had the single highest total_actual among the three — ties
  count for every tied objective, no arbitrary tiebreak)."""
  feasible = [w for w in weeks if w.get('is_feasible')]
  if not feasible:
    return None

  by_key = {key: {'label': label, 'capture_rates': [], 'weeks_won': 0} for key, label in NFL_RECAP_OBJECTIVES}
  for w in feasible:
    best_actual = w['best_possible'].get('total_actual')
    actuals = {key: w[key].get('total_actual') for key, _ in NFL_RECAP_OBJECTIVES}
    if best_actual:
      for key, _ in NFL_RECAP_OBJECTIVES:
        if actuals[key] is not None:
          by_key[key]['capture_rates'].append(100 * actuals[key] / best_actual)
    scored = {k: v for k, v in actuals.items() if v is not None}
    if scored:
      top = max(scored.values())
      for key, val in scored.items():
        if val == top:
          by_key[key]['weeks_won'] += 1

  objectives = []
  for key, _ in NFL_RECAP_OBJECTIVES:
    rates = by_key[key]['capture_rates']
    objectives.append({
      'key': key, 'label': by_key[key]['label'],
      'avg_capture_rate': round(sum(rates) / len(rates), 1) if rates else None,
      'weeks_won': by_key[key]['weeks_won'],
    })
  return {'weeks_scored': len(feasible), 'objectives': objectives}

def _attach_lineup_percentiles(weeks):
  """Mutates each feasible week dict in place, adding 'lineup_percentiles'
  ({objective_key: {'beat', 'n', 'percentile'}}) and 'comparison_
  distribution' (min/p25/median/p75/max of that week's 150 alternative-
  lineup scores — see nfl_recap._generate_comparison_lineups()). 'beat'
  is how many of the stored comparison scores our actual score beat
  (strictly), 'percentile' that as a 0-100 number. A week missing
  comparison_lineup_scores (shouldn't happen once self-healed, but a
  genuinely zero-game-history week never reaches here anyway since it's
  not is_feasible) is left untouched rather than divide-by-zero."""
  for w in weeks:
    if not w.get('is_feasible'):
      continue
    scores = w.get('comparison_lineup_scores') or []
    n = len(scores)
    if not n:
      continue
    percentiles = {}
    for key in ('recommended', 'sim_median', 'sim_ceiling'):
      actual = w[key].get('total_actual')
      if actual is None:
        continue
      beat = sum(1 for s in scores if s < actual)
      percentiles[key] = {'beat': beat, 'n': n, 'percentile': round(100 * beat / n, 1)}
    w['lineup_percentiles'] = percentiles
    w['comparison_distribution'] = {
      'min': scores[0], 'p25': scores[int(0.25 * (n - 1))], 'median': scores[n // 2],
      'p75': scores[int(0.75 * (n - 1))], 'max': scores[-1],
    }

@app.route('/nfl/recap')
def nfl_recap_page():
  """Season recap — every already-completed NFL week this season, the
  tool's pre-game recommendation vs. the true best-possible lineup in
  hindsight, both scored by real results. Computed once per week and
  cached in NflRecapWeek; see nfl_recap.py."""
  season, current_week = nfl_api.get_current_week()
  weeks = []
  for week in range(1, current_week + 1):
    recap = nfl_recap.get_or_compute_week_recap(season, week)
    if recap is not None:
      weeks.append(recap)
  weeks.reverse()
  recap_summary = _nfl_recap_season_summary(weeks)
  _attach_lineup_percentiles(weeks)

  resp = make_response(render_template('nfl_recap.html', subnav_sport='NFL',
                         recap_summary=recap_summary,
                         season=season, weeks=weeks,
                         methodology=nfl_fantasy.methodology_context()))
  return _set_last_sport_cookie(resp, 'NFL')

NFL_PLAYER_ARTICLE_LOOKBACK_DAYS = 10  # matches nfl_fantasy.surprise_play_signal()'s own default

_nfl_team_abbrev_cache = {'data': None, 'ts': 0}

def _nfl_team_abbrev_map():
  """team_id -> abbreviation, cached 24h — PlayerGameStat only stores a
  numeric opponent_id, so the player-detail gamelog table needs this just
  for display. Reuses nfl_news._fetch_espn_teams() (already built for the
  news pipeline's own team matching) rather than a second ESPN teams
  fetch living somewhere else."""
  now = time.time()
  if _nfl_team_abbrev_cache['data'] is None or now - _nfl_team_abbrev_cache['ts'] > 86400:
    try:
      import nfl_news
      teams = nfl_news._fetch_espn_teams()
      if teams:
        _nfl_team_abbrev_cache['data'] = {t['id']: t.get('abbreviation') or t.get('shortDisplayName') or '' for t in teams}
        _nfl_team_abbrev_cache['ts'] = now
    except Exception:
      pass
  return _nfl_team_abbrev_cache['data'] or {}

NFL_CARD_RECENT_WINDOW = 5  # matches Phase 1 plan's suggested recent-window size

_nfl_league_defense_cache = {'data': None, 'ts': 0, 'season': None}

def _nfl_league_defense_profile(season):
  """nfl_stats_db.get_nfl_league_defense_profile_db(), cached 20 min —
  same {'data'/'ts'} shape as _nfl_team_abbrev_cache above, just a
  shorter TTL since this one changes within a week as games go final
  (the abbrev map never changes intra-season). Keyed on `season` too so
  a week-1-of-a-new-season request doesn't serve last season's stale
  profile for its TTL window."""
  now = time.time()
  cache = _nfl_league_defense_cache
  if cache['data'] is None or cache['season'] != season or now - cache['ts'] > 1200:
    cache['data'] = nfl_stats_db.get_nfl_league_defense_profile_db(season, recent_window=NFL_CARD_RECENT_WINDOW)
    cache['ts'] = now
    cache['season'] = season
  return cache['data']


# position -> (TeamGameStat metric, display label for the fantasy-pts-allowed bar)
_NFL_POSITION_BUCKET_METRIC = {
  'QB': ('fpts_allowed_qb_pg', 'QBs'),
  'RB': ('fpts_allowed_rb_pg', 'RBs'),
  'WR': ('fpts_allowed_rec_pg', 'WR/TE'),
  'TE': ('fpts_allowed_rec_pg', 'WR/TE'),
}


def _nfl_matchup_metric(profile, team_id, metric, direction):
  """One stat, compared across every team in `profile` that has it.
  `direction` is 'higher_is_favorable' (e.g. fantasy points allowed —
  a defense that allows MORE is the easier matchup) or
  'lower_is_favorable' (e.g. points allowed — a defense's OWN quality,
  not matchup-dependent, so lower is simply better). `pct` is always
  normalized so positive == favorable regardless of which direction
  this particular metric runs, so callers (grade/scale-position) never
  need to know which one they're looking at. `rank` is always 1 =
  fewest allowed (conventional "defense rank" ordering, e.g. "24th
  against the pass"), independent of `direction`. Returns None if this
  team has no value for `metric`, or fewer than 2 teams do (nothing
  to compare against)."""
  vals = {tid: p[metric] for tid, p in profile.items() if metric in p}
  if team_id not in vals or len(vals) < 2:
    return None
  team_val = vals[team_id]
  league_avg = sum(vals.values()) / len(vals)
  rank = 1 + sum(1 for v in vals.values() if v < team_val)
  if not league_avg:
    pct = 0.0
  elif direction == 'higher_is_favorable':
    pct = (team_val / league_avg - 1) * 100
  else:
    pct = (league_avg / team_val - 1) * 100 if team_val else 0.0
  return {'team_val': team_val, 'league_avg': league_avg, 'rank': rank, 'total': len(vals), 'pct': pct}


def _nfl_matchup_grade(pct):
  """pct -> (letter, tone). tone drives the card's color (var(--win) /
  var(--warn-text) / var(--loss) in the template) — thresholds mirror
  _tier_open_bets()'s edge-pct tiering above, just centered on 0 instead
  of a one-sided edge%, since this reads as a two-sided "better/worse
  than league average" rather than a bet's always-positive edge."""
  if pct is None:
    return None, 'neutral'
  if pct >= 20: return 'A+', 'good'
  if pct >= 12: return 'A', 'good'
  if pct >= 6: return 'A-', 'good'
  if pct >= 2: return 'B+', 'good'
  if pct >= -2: return 'B', 'neutral'
  if pct >= -6: return 'B-', 'neutral'
  if pct >= -12: return 'C', 'bad'
  if pct >= -20: return 'D', 'bad'
  return 'F', 'bad'


def _nfl_scale_pos(pct):
  """pct -> 3-97 left-offset for the card's mc-track marker — same
  clamped-track idea as _chip_track_pos() above, but zoomed for a
  percent-vs-league-average range (roughly +-35%) instead of that
  function's 30-70 win-probability band."""
  if pct is None:
    return 50.0
  return round(max(3.0, min(97.0, 50 + pct * 1.4)), 1)


def _nfl_build_matchup_card(profile, team_id, position):
  """Builds the template's `matchup` dict for one player-detail card, or
  None if this team has no stored games to compare (brand-new season,
  bye-adjacent gap, etc — the template falls back to the plain
  recent/season tables with no verdict section in that case). DST cards
  grade the team's OWN points-allowed vs league average (not opponent-
  dependent — there's no "fantasy points allowed to a defense" stat);
  every offensive position grades the OPPONENT defense's fantasy points
  allowed to that position bucket, same framing as the mockup this card
  is based on."""
  if position == 'DST':
    m = _nfl_matchup_metric(profile, team_id, 'points_allowed_pg', 'lower_is_favorable')
    if not m:
      return None
    label, bucket_label = 'points allowed per game', None
  else:
    metric, bucket_label = _NFL_POSITION_BUCKET_METRIC.get(position, (None, None))
    if not metric:
      return None
    m = _nfl_matchup_metric(profile, team_id, metric, 'higher_is_favorable')
    if not m:
      return None
    label = f'fantasy points allowed to {bucket_label}'

  grade, tone = _nfl_matchup_grade(m['pct'])
  rank = m['rank']
  suffix = 'th' if 11 <= rank % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th')
  return {
    **m, 'grade': grade, 'tone': tone, 'label': label, 'bucket_label': bucket_label,
    'scale_pos': _nfl_scale_pos(m['pct']), 'is_dst': position == 'DST',
    'rank_label': f'{rank}{suffix}', 'sample_games': profile.get(team_id, {}).get('games'),
  }


# Points added to ESPN's weekly projection for a matchup grade. 2026-12-16
# backtest (full PPR, wks 1-14, grades rebuilt from games before each
# matchup): A-D grades land on ESPN's projection (adjusting for them flipped
# calls at a coin-flip 50-51% out of sample), but F grades ran under it,
# QB -3.4 and WR -1.4 raw (clustered by defense-week, both season halves);
# RB/TE F showed nothing. Fit on weeks 1-7 or 1-9 and tested on the rest,
# the F QB/WR adjustment improved MAE and pick-right, with 54-59% of the
# calls it flipped going its way. Values are the full-season fit shrunk by
# sample size (n / (n + 50)). Refit as the season grows.
NFL_MATCHUP_ADJ = {('QB', 'F'): -1.7, ('WR', 'F'): -0.9}


def _nfl_matchup_adjustment(season, position, opp_id):
  """(points, grade) for espn_fantasy's start/sit projections, or None."""
  if position not in ('QB', 'WR'):
    return None
  m = _nfl_build_matchup_card(_nfl_league_defense_profile(season), str(opp_id), position)
  pts = NFL_MATCHUP_ADJ.get((position, m['grade'])) if m else None
  return (pts, m['grade']) if pts else None


espn_fantasy.set_matchup_adjuster(_nfl_matchup_adjustment)


_nfl_kicking_cache = {}


def _nfl_kicking_context(game_id, team_id):
  """{'fg': [(yards, made)], 'rz': red-zone drives, 'td': offensive TDs} for
  one team's offense in one game, from play-by-play, for the kicker lines
  on the start/sit player card; None if the game's plays aren't stored.
  Memoized per game once stored (a finished game's plays don't change)."""
  key = str(game_id or '')
  if key not in _nfl_kicking_cache:
    with app.app_context():   # start/sit loads leagues in worker threads
      rows = (NflPlay.query
              .filter(NflPlay.game_id == key, NflPlay.is_no_play.isnot(True),
                      db.or_(NflPlay.is_redzone.is_(True), NflPlay.play_type.like('Field Goal%'),
                             NflPlay.play_type.in_(('Passing Touchdown', 'Rushing Touchdown'))))
              .order_by(NflPlay.sequence_number)
              .with_entities(NflPlay.offense_team_id, NflPlay.drive_id, NflPlay.is_redzone,
                             NflPlay.play_type, NflPlay.text)
              .all()) if key else []
    if not rows:
      return None
    teams = defaultdict(lambda: {'fg': [], 'rz': set(), 'td': 0})
    for team, drive, rz, kind, txt in rows:
      t = teams[str(team)]
      if rz and drive:
        t['rz'].add(drive)
      if kind in ('Passing Touchdown', 'Rushing Touchdown'):
        t['td'] += 1
      elif kind.startswith('Field Goal'):
        m = re.search(r'(\d+)\s*(?:yard|yd)', txt or '', re.I)
        if m:
          t['fg'].append((int(m.group(1)), kind == 'Field Goal Good'))
    _nfl_kicking_cache[key] = {k: {**v, 'rz': len(v['rz'])} for k, v in teams.items()}
  return _nfl_kicking_cache[key].get(str(team_id), {'fg': [], 'rz': 0, 'td': 0})


espn_fantasy.set_kicking_context(_nfl_kicking_context)


def _nfl_market_lines(season, week):
  """{ESPN team id: DraftKings implied points} for espn_fantasy's market
  adjustment (QB and D/ST projections)."""
  with app.app_context():   # start/sit loads leagues in worker threads
    games = nfl_api.build_week_games_light(week, season)['games']
    lines = _nfl_game_lines(games)
  return {int(t['id']): lines[t['abbr']]['implied']
          for g in games for t in (g['home'], g['away']) if t.get('id') and t.get('abbr') in lines}


espn_fantasy.set_market_lines(_nfl_market_lines)
espn_fantasy.set_prop_lines(nfl_props.week_lines)


def _nfl_dst_card_context(team_id, opponent_team_id, season):
  """Builds the two sections a D/ST player-detail card needs: this team's
  OWN defensive production (recent window vs. season-to-date, so the card
  can show a trend, not just one number — see get_dst_card_data_db()'s
  docstring for why that's a single batched read, not one query per
  metric) and the opposing offense's own recent output. Keeping these as
  clearly separate dicts mirrors the Phase 1 plan's "D/ST cards show their
  own defensive stats and separately show the opposing offense"
  requirement — upstream of this, nothing here feeds the projection, same
  display-only convention as the sentiment/splits/explosiveness blocks
  already on this card.

  Returns (own_defense, opponent_offense). own_defense = {'recent':
  {...per-game averages, 'games': N} or None, 'season': {...same shape} or
  None} — a side is None if that team has zero stored games in that
  window (see get_dst_card_data_db()). opponent_offense = {...per-game
  averages, 'games': N} or None."""
  own_defense = nfl_stats_db.get_dst_card_data_db(team_id, season, recent_window=NFL_CARD_RECENT_WINDOW)
  if own_defense['recent'] is None and own_defense['season'] is None:
    own_defense = None

  opponent_offense = _nfl_team_offense_snapshot(opponent_team_id) if opponent_team_id else None
  return own_defense, opponent_offense


def _nfl_team_offense_snapshot(team_id, recent_window=NFL_CARD_RECENT_WINDOW):
  """Last `recent_window` games' per-game offensive output for `team_id`
  (pass/rush volume+yards, giveaways) — the same shape _nfl_dst_card_
  context() builds for the OPPONENT offense a DST card faces, factored
  out so /nfl/compare can call it for a player's OWN team too (as a
  stand-in "offensive environment" signal alongside that player's
  defensive matchup grade). Returns None if this team has no stored
  games in the window."""
  offense_list, _ = nfl_stats_db.get_team_game_aggregates_db(team_id, limit=recent_window)
  if not offense_list:
    return None
  games = len(offense_list)
  return {
    'games': games,
    'pass_att_pg': sum(o['pass_att'] for o in offense_list) / games,
    'pass_yds_pg': sum(o['pass_yds'] for o in offense_list) / games,
    'pass_td_pg': sum(o['pass_td'] for o in offense_list) / games,
    'rush_att_pg': sum(o['rush_att'] for o in offense_list) / games,
    'rush_yds_pg': sum(o['rush_yds'] for o in offense_list) / games,
    'recv_tgt_pg': sum(o['recv_tgt'] for o in offense_list) / games,
    'recv_yds_pg': sum(o['recv_yds'] for o in offense_list) / games,
    'giveaways_pg': sum(o['giveaways'] for o in offense_list) / games,
  }


@app.route('/nfl/players')
def nfl_players():
  """Player rankings for one NFL week — every skill player/DST in that
  week's full slate (no game-subset picker, unlike /nfl/lineup; this page
  answers "who's projected well this week," it doesn't build a lineup),
  sorted by projected FanDuel points, filterable/sortable/searchable
  client-side same as the lineup builder's pool table. Clicking a name
  fetches /nfl/player/<id> into the shared bottom sheet (base.html's
  gameDetailsSheet, reused for its slide-up chrome — see this page's
  own openPlayerDetail() JS, which populates it via fetch rather than
  the game-card pattern's "move an existing DOM node" trick, since
  pre-rendering a hidden detail panel for every one of a few hundred
  players up front would be wasteful.)"""
  week = request.args.get('week', type=int)
  week_ctx = nfl_api.build_week_games_light(week)
  games = week_ctx['games']

  pool = nfl_fantasy.build_player_pool(games) if games else []
  # One number across the app: ESPN's projection under your league's scoring
  # (what Start/Sit uses), not this app's FanDuel-scored model, which tested
  # no better. The DFS Lab keeps its own FanDuel numbers.
  import espn_fantasy
  espn = espn_fantasy.week_projections(week_ctx['season'], week_ctx['week']) if pool else {}
  for p in pool:
    p['espn'] = espn.get(espn_fantasy.espn_id(p['id']))
  rank_key = lambda p: (p['espn'] is not None, p['espn'] if p['espn'] is not None else p['projection'])
  by_position = defaultdict(list)
  for p in pool:
    by_position[p['position']].append(p)
  for players in by_position.values():
    players.sort(key=rank_key, reverse=True)
    for i, p in enumerate(players, start=1):
      p['position_rank'] = i
  pool.sort(key=rank_key, reverse=True)

  resp = make_response(render_template('nfl_players.html', week_ctx=week_ctx, subnav_sport='NFL', pool=pool))
  return _set_last_sport_cookie(resp, 'NFL')

@app.route('/nfl/defense')
def nfl_defense_page():
  """Individual-DEFENDER season leaderboard — sacks, tackles, tackles
  for loss, passes defended, QB hits, interceptions, and fumbles
  recovered, summed from real box scores (nfl_stats_db.
  get_defender_season_stats_db()). Nothing in this app surfaced this at
  the PLAYER level before — only team-level DST aggregation
  (nfl_fantasy.aggregate_dst_game(), used for FanDuel DST scoring)
  existed. Position/team display name come from a CURRENT-roster lookup
  (nfl_roster_api.get_defense_roster()) per team actually present in this
  season's stats, same staleness caveat as every other current-roster-
  dependent page here (nfl_recap.py's docstring states it plainest): a
  player traded/cut since won't resolve a position, and shows as '?'
  rather than being dropped.

  `season` (optional query param): defaults to the current season. No
  week picker — these are SEASON totals, not a single week's slate."""
  import nfl_roster_api

  season = request.args.get('season', type=int) or nfl_api.get_current_week()[0]
  rows = nfl_stats_db.get_defender_season_stats_db(season)

  team_abbrevs = _nfl_team_abbrev_map()
  # All 32 rosters in parallel — fetched one at a time on a cold cache they
  # were ~16s of this page's load.
  team_ids = sorted({r['team_id'] for r in rows if r['team_id']})
  with ThreadPoolExecutor(max_workers=8) as pool:
    position_by_team = dict(zip(team_ids, pool.map(nfl_roster_api.get_defense_roster, team_ids)))

  for r in rows:
    r['position'] = position_by_team.get(r['team_id'], {}).get(r['player_id'], '?')
    r['team_abbrev'] = team_abbrevs.get(r['team_id'], r['team_id'] or '?')
  rows.sort(key=lambda r: (r['sacks'], r['tfl'], r['tackles']), reverse=True)

  resp = make_response(render_template('nfl_defense.html', subnav_sport='NFL', season=season, rows=rows))
  return _set_last_sport_cookie(resp, 'NFL')

@app.route('/nfl/player/<player_id>')
def nfl_player_detail(player_id):
  """HTML fragment (not a full page) rendered into the shared bottom
  sheet by templates/nfl_players.html's openPlayerDetail() JS. `week`
  (query param, optional): which week's slate/projection/article-window
  to show, same default as /nfl/players.

  Articles/sentiment are scoped to a window ending at that week's games
  and starting NFL_PLAYER_ARTICLE_LOOKBACK_DAYS before them — deliberately
  NOT nfl_fantasy.surprise_play_signal()'s "last N days from right now"
  convention, since that would show the wrong window entirely for a
  past or future week; this needs to make sense under the page's own
  week nav, not just for the live current week.

  Display-only, same as surprise_play_signal(): the sentiment score and
  article list are shown as context next to the projection, they don't
  feed into it — confirmed as this feature's scope, not an oversight.
  DST entries use their team_id (parsed from the pool id's 'DST_<id>'
  shape) for team-level sentiment/articles instead of a player gamelog,
  since nfl_stats_db.get_player_gamelog_db() has nothing to return for a
  team defense."""
  week = request.args.get('week', type=int)
  if request.headers.get('Sec-Fetch-Mode') == 'navigate':
    # Opened directly (not fetched into the sheet): show it on its page.
    return redirect(url_for('nfl_players', player=player_id, week=week))
  week_ctx = nfl_api.build_week_games_light(week)
  games = week_ctx['games']

  pool = nfl_fantasy.build_player_pool(games) if games else []
  player = next((p for p in pool if p['id'] == player_id), None)
  if player is None:
    return render_template('_nfl_player_detail.html', player=None)
  import espn_fantasy
  player['espn'] = espn_fantasy.week_projections(week_ctx['season'], week_ctx['week']).get(espn_fantasy.espn_id(player_id))

  same_position = sorted((p for p in pool if p['position'] == player['position']),
                          key=lambda p: p['projection'], reverse=True)
  position_rank = next((i for i, p in enumerate(same_position, start=1) if p['id'] == player_id), None)

  is_dst = player['position'] == 'DST'
  gamelog = []
  splits = None
  opponent_explosiveness = None
  team_abbrevs = _nfl_team_abbrev_map()
  abbrev_to_team_id = {v: k for k, v in team_abbrevs.items()}
  opponent_team_id = abbrev_to_team_id.get(player.get('opponent'))
  season = nfl_api._get_nfl_season()

  if not is_dst:
    for g in nfl_stats_db.get_player_gamelog_db(player_id, limit=8):
      gamelog.append({
        'date': g['date'], 'is_home': g['is_home'],
        'opponent': team_abbrevs.get(g['opponent_id'], g['opponent_id']),
        'fantasy_points': nfl_fantasy.compute_fantasy_points(g['categories']),
      })
    # Display-only context (see get_player_usage_card_data_db()'s docstring
    # for why this doesn't feed the projection) — recent-vs-season usage,
    # long/short run-pass splits, red-zone usage, target share.
    splits = nfl_stats_db.get_player_usage_card_data_db(player_id, season)

  dst_own_defense = dst_opponent_offense = None
  opponent_defense = None
  league_profile = _nfl_league_defense_profile(season)
  if is_dst:
    own_team_id = player_id[len('DST_'):]
    matchup = _nfl_build_matchup_card(league_profile, own_team_id, 'DST')
    dst_own_defense, dst_opponent_offense = _nfl_dst_card_context(own_team_id, opponent_team_id, season)
    if opponent_team_id:
      # Low-value for a DST card (the opposing team's own defensive
      # explosiveness doesn't bear on this DST's matchup — dst_opponent_
      # offense above is what actually matters here) but kept as the
      # pre-existing generic block rather than removed, out of scope for
      # this pass.
      opponent_explosiveness = nfl_stats_db.get_team_explosiveness_db(opponent_team_id, limit=8)
  elif opponent_team_id:
    # Richer opponent-defense read for an OFFENSIVE player's card: red-zone
    # TD rate/explosive plays allowed (recent vs. season) plus rushing/
    # receiving/passing yards and TDs allowed broken out by position
    # bucket — see get_opponent_defense_card_data_db()'s docstring for the
    # QB/RB/REC(WR+TE) grouping this is limited to.
    opponent_defense = nfl_stats_db.get_opponent_defense_card_data_db(
      opponent_team_id, season, recent_window=NFL_CARD_RECENT_WINDOW)
    if opponent_defense['recent'] is None and opponent_defense['season'] is None:
      opponent_defense = None
    matchup = _nfl_build_matchup_card(league_profile, opponent_team_id, player['position'])
  else:
    matchup = None

  if games:
    week_dates = [nfl_api._event_date_et(g['game_time_utc']) for g in games]
    week_start, week_end = min(week_dates), max(week_dates)
  else:
    week_start = week_end = datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d')
  article_start = (datetime.strptime(week_start, '%Y-%m-%d')
                    - timedelta(days=NFL_PLAYER_ARTICLE_LOOKBACK_DAYS)).strftime('%Y-%m-%d')

  lookup = {'team_id': player_id[len('DST_'):]} if is_dst else {'player_id': player_id}
  daily = nfl_stats_db.get_daily_sentiment(start=article_start, end=week_end, **lookup)
  sentiment_score = sum(d['mean_score'] for d in daily) / len(daily) if daily else None
  articles = nfl_stats_db.get_player_articles(start=article_start, end=week_end, limit=10, **lookup)

  return render_template('_nfl_player_detail.html', player=player, position_rank=position_rank,
                          is_dst=is_dst, gamelog=gamelog, sentiment_score=sentiment_score,
                          articles=articles, week_start=week_start, week_end=week_end,
                          splits=splits, opponent_explosiveness=opponent_explosiveness,
                          dst_own_defense=dst_own_defense, dst_opponent_offense=dst_opponent_offense,
                          opponent_defense=opponent_defense, matchup=matchup)

@app.route('/nfl/compare')
def nfl_compare():
  """Side-by-side "who should I start" comparison for two players in one
  week's slate — reuses the same build_player_pool() projection every
  other fantasy page relies on, plus the opponent matchup-grade machinery
  from nfl_player_detail() (_nfl_build_matchup_card) for defensive
  context, and _nfl_team_offense_snapshot() for each player's OWN team's
  recent offensive volume as an "offensive environment" stand-in — there's
  no separate offense-strength model in this app, so this is display-only
  context next to the projection, same convention as every other card here.

  `a`/`b` (query params): free-text player names, resolved against this
  week's pool via exact-then-substring case-insensitive match (so
  "Jayden Daniels" or just "Daniels" both work, as long as "Daniels" isn't
  ambiguous). `week` (optional): same default as every other /nfl/* page."""
  week = request.args.get('week', type=int)
  week_ctx = nfl_api.build_week_games_light(week)
  games = week_ctx['games']
  pool = nfl_fantasy.build_player_pool(games) if games else []

  name_a = (request.args.get('a') or '').strip()
  name_b = (request.args.get('b') or '').strip()

  def resolve(name):
    if not name:
      return None, None
    lname = name.lower()
    exact = next((p for p in pool if p['name'].lower() == lname), None)
    if exact:
      return exact, None
    matches = [p for p in pool if lname in p['name'].lower()]
    if len(matches) == 1:
      return matches[0], None
    if not matches:
      return None, f'No player matching "{name}" in this week’s pool.'
    return None, f'"{name}" matches {len(matches)} players — try a fuller name.'

  player_a, error_a = resolve(name_a)
  player_b, error_b = resolve(name_b)

  team_abbrevs = _nfl_team_abbrev_map()
  abbrev_to_team_id = {v: k for k, v in team_abbrevs.items()}
  season = nfl_api._get_nfl_season()
  league_profile = _nfl_league_defense_profile(season)

  def build_side(player):
    if not player:
      return None
    is_dst = player['position'] == 'DST'
    own_team_id = abbrev_to_team_id.get(player.get('team'))
    opponent_team_id = abbrev_to_team_id.get(player.get('opponent'))
    if is_dst:
      matchup = _nfl_build_matchup_card(league_profile, own_team_id, 'DST') if own_team_id else None
    else:
      matchup = _nfl_build_matchup_card(league_profile, opponent_team_id, player['position']) if opponent_team_id else None
    offense = _nfl_team_offense_snapshot(own_team_id) if own_team_id and not is_dst else None
    return {'player': player, 'matchup': matchup, 'offense': offense, 'is_dst': is_dst}

  side_a = build_side(player_a)
  side_b = build_side(player_b)

  verdict = None
  if side_a and side_b:
    pa, pb = side_a['player'], side_b['player']
    diff = pa['projection'] - pb['projection']
    if diff >= 0:
      leader, trailer, lead_side, trail_side = pa, pb, side_a, side_b
    else:
      leader, trailer, lead_side, trail_side = pb, pa, side_b, side_a
    # Flag when the trailing player's matchup grades meaningfully better
    # than the leader's — a display-only nudge that the raw projection
    # gap may be overstating the gap, never a change to either projection.
    matchup_swings = (trail_side['matchup'] and lead_side['matchup']
                       and trail_side['matchup']['tone'] == 'good' and lead_side['matchup']['tone'] == 'bad')
    verdict = {
      'leader_name': leader['name'], 'trailer_name': trailer['name'],
      'diff': abs(diff), 'close': abs(diff) < 2.0, 'matchup_swings': matchup_swings,
    }

  resp = make_response(render_template('nfl_compare.html', week_ctx=week_ctx, subnav_sport='NFL',
                         name_a=name_a, name_b=name_b, error_a=error_a, error_b=error_b,
                         side_a=side_a, side_b=side_b, verdict=verdict,
                         player_names=sorted({p['name'] for p in pool})))
  return _set_last_sport_cookie(resp, 'NFL')


# ── The Ouija Board (/stats/matchups) ────────────────────────────────────
_matchup_board_cache = {}   # day -> (ts, board)
_MATCHUP_BOARD_TTL = 300


def _nfl_line_move_text(g):
  """'Line ▲ toward DET' from the opening vs current home moneyline, or ''."""
  odds = g.get('odds') or {}
  opened, now = odds.get('opening_home'), odds.get('home_best')
  if opened is None or now is None or opened == now:
    return ''
  imp = lambda a: (-a / (-a + 100)) if a < 0 else (100 / (a + 100))
  home, away = g['home']['abbr'], g['away']['abbr']
  return f'Line ▲ toward {home}' if imp(now) > imp(opened) else f'Line ▲ toward {away}'


def _build_nfl_matchup_board(day=None):
  """Everything /stats/matchups shows for one NFL slate day, as plain
  JSON-able data. See matchup_board.py for the three signals and the
  verdict rules. `day` is 'YYYY-MM-DD' within the current week; defaults to
  today if today has games, else the next day that does."""
  import matchup_board as mb

  week_ctx = nfl_api.build_week_schedule_context()
  _stamp_confidence_blend(week_ctx['days'], 'NFL')
  season, wk = week_ctx['season'], week_ctx['week']
  days = [d for d in week_ctx['days'] if d['games']]
  today = datetime.now(_ET).strftime('%Y-%m-%d')
  if day not in {d['date'] for d in days}:
    future = [d for d in days if d['date'] >= today]
    day = (future[0] if future else (days[-1] if days else {'date': today}))['date']

  sims = nfl_stats_db.get_sim_game_summary_db(season, wk)
  profile = _nfl_league_defense_profile(season)

  # Once a game kicks off the live feed stops carrying a spread, so live and
  # final games fall back to the line frozen at kickoff (GamePrediction.
  # spread_pick_line: updated while Preview, never after).
  # Started/finished games are also read from kickoff-time inputs (stored
  # model factors, point diff from earlier games only), so looking back at a
  # final shows the read as it stood, not one rebuilt with that game's result.
  frozen = {}
  week_dates = [d['date'] for d in week_ctx['days']]
  if week_dates:
    for p in GamePrediction.query.filter(GamePrediction.sport == 'NFL',
                                         GamePrediction.game_date.in_(week_dates)).all():
      frozen[(p.game_date, p.home_team, p.away_team)] = p
  season_log = []
  try:
    season_log = nfl_api._get_season_game_log(season)
  except Exception:
    app.logger.exception('season game log failed')

  def diff_before(team_name, before):
    games_ = [(lg['home_score'] - lg['away_score']) if lg['home_name'] == team_name else (lg['away_score'] - lg['home_score'])
              for lg in season_log if lg['game_date'] < before and team_name in (lg['home_name'], lg['away_name'])]
    return sum(games_) / len(games_) if games_ else None

  # Point differential per game, straight from the season game log. Only
  # trusted when the log holds every game the team's record says it has
  # played: ESPN week fetches can fail quietly, and a two-game sample would
  # make the "form" signal swing wildly (seen locally: DEN +18.5).
  diff_pg = {}
  try:
    pts = defaultdict(lambda: [0, 0, 0])
    for lg in season_log:
      for name, f, ag in ((lg['home_name'], lg['home_score'], lg['away_score']),
                          (lg['away_name'], lg['away_score'], lg['home_score'])):
        pts[name][0] += f
        pts[name][1] += ag
        pts[name][2] += 1
    for d in week_ctx['days']:
      for g in d['games']:
        for t in (g['home'], g['away']):
          played = (t.get('wins') or 0) + (t.get('losses') or 0)
          f, ag, n = pts.get(t.get('name'), (0, 0, 0))
          if n and n >= played:
            diff_pg[t.get('name')] = (f - ag) / n
  except Exception:
    app.logger.exception('season game log failed')
  offense_cache = {}

  def offense(team_id):
    if team_id not in offense_cache:
      offense_cache[team_id] = _nfl_team_offense_snapshot(team_id) if team_id else None
    return offense_cache[team_id]

  def grades(off_abbr, def_id):
    out = []
    for pos, label in (('QB', 'QB'), ('RB', 'RB'), ('WR', 'WR/TE')):
      card = _nfl_build_matchup_card(profile, def_id, pos) if def_id else None
      pct = round(card['pct']) if card else None
      out.append({'pos': label, 'grade': card['grade'] if card else '—', 'pct': pct,
                  'tone': mb.grade_style(pct)})
    return out

  # Player sim distributions for the whole week (same pipeline as the Lab).
  light = nfl_api.build_week_games_light(wk)
  pool = nfl_fantasy.build_player_pool(light['games']) if light['games'] else []
  if pool:
    nfl_fantasy.attach_sim_data(pool, season, wk)
    live_odds = {g['game_id']: g.get('odds') or {} for d in week_ctx['days'] for g in d['games']}
    nfl_fantasy.attach_combined(pool, _nfl_implied_points_by_team(light['games'], live_odds))
    _snapshot_nfl_projections(pool, light['games'], season, wk)
  for p in pool:
    p['likely_out'] = bool(p.get('game_id')) and p['projection'] >= 12 and p['sim_median'] < 2.5
  players_by_team = defaultdict(list)
  for p in pool:
    if p['position'] != 'DST' and p.get('team'):
      players_by_team[p.get('team')].append(p)

  rushers_by_team = defaultdict(list)
  try:
    abbrev = _nfl_team_abbrev_map()
    for d in nfl_stats_db.get_defender_season_stats_db(season):
      if d.get('sacks') or d.get('qb_hits'):
        rushers_by_team[abbrev.get(str(d['team_id']), abbrev.get(d['team_id']))].append(d)
    for t in rushers_by_team:
      rushers_by_team[t].sort(key=lambda d: (d['sacks'], d['qb_hits']), reverse=True)
  except Exception:
    app.logger.exception('defender stats failed')

  def player_row(p, opp_def_id):
    card = _nfl_build_matchup_card(profile, opp_def_id, p['position']) if opp_def_id else None
    pct = round(card['pct']) if card else None
    return {'id': p['id'], 'name': p['name'], 'pos': p['position'], 'team': p.get('team'),
            'proj': round(p['projection'], 1), 'floor': round(p['sim_floor'], 1),
            'med': round(p['sim_median'], 1), 'ceil': round(p['sim_ceiling'], 1),
            'out': p['likely_out'], 'boom': (not p['likely_out']) and p['sim_ceiling'] >= 25,
            'has_sim': bool(p.get('game_id')),
            'comb': p.get('combined'), 'comb_floor': p.get('comb_floor'), 'comb_ceil': p.get('comb_ceiling'),
            'comb_market': p.get('comb_market'), 'implied': p.get('implied_pts'),
            'grade': card['grade'] if card else None, 'pct': pct, 'tone': mb.grade_style(pct)}

  games_out = []
  for d in week_ctx['days']:
    for g in d['games']:
      home, away = g['home'], g['away']
      h, a = home['abbr'], away['abbr']
      odds = g.get('odds') or {}
      g_date = _et_date(g.get('game_time_utc') or '')
      pred = frozen.get((g_date, home.get('name'), away.get('name')))
      started = g.get('status') != 'Preview'
      mkt_h = odds.get('home_spread')
      line_source = 'live'
      if mkt_h is None and pred is not None and pred.spread_pick_line is not None:
        mkt_h, line_source = pred.spread_pick_line, 'kickoff'
      elif mkt_h is None:
        line_source = None
      model = g.get('model') or {}
      model_hp = model.get('final_home_prob', model.get('home_prob'))
      factors = model.get('factors')
      if started and pred is not None and pred.home_prob is not None:
        model_hp = pred.home_prob
        try:
          factors = [tuple(f) for f in json.loads(pred.factors_json or '[]')]
        except (TypeError, ValueError):
          factors = []
      margin = spread_model.best_margin('NFL', factors, model_hp) if model_hp is not None else None
      model_h = mb.spread_from_margin(margin)
      sim = sims.get(g['game_id'])
      sim_h = sim['home_avg_score'] if sim else None
      sim_a = sim['away_avg_score'] if sim else None
      if started:
        diff = lambda t, _d=g_date: diff_before(t.get('name'), _d)
      else:
        diff = lambda t: diff_pg.get(t.get('name'))
      read = mb.read_game(mkt_h, model_h, sim_h, sim_a, diff(home), diff(away))
      vol_a, vol_h = offense(away.get('id')), offense(home.get('id'))
      script = mb.script_read(a, h, vol_a, vol_h, sim_a, sim_h)
      move = _nfl_line_move_text(g)
      total = round(sim_h + sim_a) if sim else None

      def team_side(t, diff_pg, line, sim_pts):
        split = f"{t.get('split_w', 0)}–{t.get('split_l', 0)} {(t.get('split_label') or '').lower()}".strip()
        return {'abbr': t['abbr'], 'id': t.get('id'), 'logo': t.get('logo_url'),
                'record': f"{t.get('wins', 0)}–{t.get('losses', 0)}", 'split': split,
                'diff_pg': None if diff_pg is None else round(diff_pg, 1),
                'line': mb.fmt_line(line), 'sim': None if sim_pts is None else round(sim_pts)}

      def vol(v):
        return None if not v else {k: round(v[k], 1) for k in ('pass_att_pg', 'pass_yds_pg', 'rush_att_pg', 'rush_yds_pg')}

      sides = []
      for t, opp in ((away, home), (home, away)):
        ps = sorted(players_by_team.get(t['abbr'], []), key=lambda p: p['sim_median'], reverse=True)[:7]
        sides.append({'team': t['abbr'], 'players': [player_row(p, opp.get('id')) for p in ps],
                      'rush': [{'name': r['player_name'], 'sacks': r['sacks'], 'hits': r['qb_hits']}
                               for r in rushers_by_team.get(t['abbr'], [])[:2]]})

      try:
        kick = datetime.fromisoformat(g['game_time_utc'].replace('Z', '+00:00')).astimezone(_ET)
        kick_label = kick.strftime('%-I:%M %p')
      except (ValueError, AttributeError):
        kick, kick_label = None, ''
      entry = {
        'id': f'{a}-{h}', 'game_id': g['game_id'], 'day': d['date'], 'kick': kick.isoformat() if kick else None,
        'time': kick_label, 'status': g.get('status'), 'away': a, 'home': h,
        'href': url_for('nfl_game_detail_page', game_id=g['game_id']),
        'teams': [team_side(away, diff(away), None if mkt_h is None else -mkt_h, sim_a),
                  team_side(home, diff(home), mkt_h, sim_h)],
        'mkt_h': mkt_h, 'mkt_label': f'{h} {mb.fmt_line(mkt_h)}' if mkt_h is not None else None,
        'line_source': line_source,
        'move': move,
        'wp': {'market': round(odds['home_implied'] * 100) if odds.get('home_implied') else None,
               'model': round(model_hp * 100) if model_hp is not None else None,
               'sim': round(sim['home_win_pct']) if sim else None},
        'sim_score': f'{a} {sim_a:.0f}–{sim_h:.0f} {h}' if sim else None,
        'total': total, 'env': mb.env_tag(total),
        'fx': [{'label': f'{a} O vs {h} D', 'cells': grades(a, home.get('id')), 'vol': vol(vol_a)},
               {'label': f'{h} O vs {a} D', 'cells': grades(h, away.get('id')), 'vol': vol(vol_h)}],
        'pace': script['pace'], 'script': script['text'],
        'sides': sides, 'vol': {'away': vol(vol_a), 'home': vol(vol_h)},
      }
      if read:
        side_team = h if read['side'] == 'home' else a
        entry.update({
          'verdict': read['verdict'], 'comp': round(read['comp'], 2), 'agree': read['agree'],
          'oppose': read['oppose'], 'n_signals': read['n_signals'], 'side_team': side_team,
          'side_label': f"{side_team} {mb.fmt_line(read['side_line'])}", 'is_dog': read['is_dog'],
          'edges': {k: None if v is None else round(v, 2) for k, v in read['edges'].items()},
          'why': mb.why_text(h, a, read, move),
        })
      else:
        entry.update({'verdict': None, 'why': ('No market spread was posted for this game, so there is nothing to read against.'
                                               if g.get('status') != 'Preview' else
                                               'No market spread yet, so there is nothing to read against.')})
      games_out.append(entry)

  day_games = [g for g in games_out if g['day'] == day]
  board_ids = {g['id'] for g in day_games}

  # Fantasy points allowed: one row per offense on the day's slate.
  heat, spots = [], []
  for g in day_games:
    for i, fx in enumerate(g['fx']):
      team = g['away'] if i == 0 else g['home']
      opp = g['home'] if i == 0 else g['away']
      v = g['vol']['away' if i == 0 else 'home']
      heat.append({'game': f"{g['away']} @ {g['home']}" if i == 0 else '', 'team': team, 'opp': opp,
                   'cells': fx['cells'], 'vol': v})
      roster = players_by_team.get(team, [])
      for c in fx['cells']:
        if c['pct'] is None:
          continue
        want = ('WR', 'TE') if c['pos'] == 'WR/TE' else (c['pos'],)
        cands = sorted((p for p in roster if p['position'] in want and not p['likely_out']),
                       key=lambda p: p['sim_median'], reverse=True)
        spots.append({'team': team, 'pos': c['pos'], 'opp': opp, 'pct': c['pct'],
                      'player': cands[0]['name'] if cands else None,
                      'med': round(cands[0]['sim_median'], 1) if cands else None})
  smash = sorted(spots, key=lambda s: s['pct'], reverse=True)[:8]
  walls = sorted(spots, key=lambda s: s['pct'])[:8]

  # Players of the day + likely-out list, from the day's games only.
  by_id = {g['id']: g for g in day_games}
  team_game = {}
  for g in day_games:
    team_game[g['away']] = g
    team_game[g['home']] = g
  day_players = [p for t, ps in players_by_team.items() if t in team_game for p in ps]
  pod = []
  for pos, label in (('QB', 'Quarterbacks'), ('RB', 'Running backs'), ('WR', 'Receivers'), ('TE', 'Tight ends')):
    rows = []
    for p in sorted((p for p in day_players if p['position'] == pos and not p['likely_out']),
                    key=lambda p: p['sim_median'], reverse=True)[:5]:
      g = team_game[p['team']]
      opp = g['home'] if g['away'] == p['team'] else g['away']
      opp_id = next((t['id'] for t in g['teams'] if t['abbr'] == opp), None)
      row = player_row(p, opp_id)
      row['opp'] = opp
      if g.get('verdict') in ('TARGET', 'LEAN'):
        row['game_read'] = 'on our side' if g['side_team'] == p['team'] else 'against our side'
        row['game_read_tone'] = 'good' if g['side_team'] == p['team'] else 'muted'
      else:
        row['game_read'] = (g.get('verdict') or '').lower()
        row['game_read_tone'] = 'muted'
      rows.append(row)
    pod.append({'pos': label, 'rows': rows})
  outs = [{'name': p['name'], 'team': p['team'], 'pos': p['position'],
           'proj': round(p['projection'], 1), 'med': round(p['sim_median'], 1)}
          for p in day_players if p['likely_out']]
  rushers = sorted(({'name': r['player_name'], 'team': t, 'opp': (team_game[t]['home'] if team_game[t]['away'] == t else team_game[t]['away']),
                     'sacks': r['sacks'], 'hits': r['qb_hits']}
                    for t in team_game for r in rushers_by_team.get(t, [])[:2]),
                   key=lambda r: (r['sacks'], r['hits']), reverse=True)[:8]

  envs = sorted((g for g in day_games if g['total'] is not None), key=lambda g: g['total'], reverse=True)
  read_games = [g for g in day_games if g.get('verdict')]
  targets = sorted((g for g in read_games if g['verdict'] == 'TARGET'), key=lambda g: abs(g['comp']), reverse=True)
  avoids = [g for g in read_games if g['verdict'] == 'STAY AWAY']
  dogs = sum(1 for g in read_games if g['is_dog'] and abs(g['comp']) >= 0.5)
  leaning = sum(1 for g in read_games if abs(g['comp']) >= 0.5)

  glance = []
  if read_games:
    mism = max(read_games, key=lambda g: abs(g['mkt_h']))
    fav = mism['home'] if mism['mkt_h'] < 0 else mism['away']
    glance.append({'label': 'Biggest mismatch on paper', 'game': f"{mism['away']} @ {mism['home']}",
                   'sub': f"{mism['teams'][0]['record']} at {mism['teams'][1]['record']} · {fav} {mb.fmt_line(-abs(mism['mkt_h']))}"})
    close = min(read_games, key=lambda g: abs(g['mkt_h']))
    glance.append({'label': 'Tightest line', 'game': f"{close['away']} @ {close['home']}",
                   'sub': f"{close['mkt_label']} · {close['teams'][0]['record']} at {close['teams'][1]['record']}"})
  if envs:
    glance.append({'label': 'Best fantasy environment', 'game': f"{envs[0]['away']} @ {envs[0]['home']}",
                   'sub': f"Sim total {envs[0]['total']} pts"})
  paper = _paper_record('NFL')
  if paper and paper['graded']:
    roi = paper['roi'] or 0.0
    glance.append({'label': 'Model paper record', 'game': f"{paper['wins']}–{paper['losses']} · {roi:+.1f}%",
                   'ledger': True, 'roi': roi,
                   'sub': 'ROI' + (f" · beat close {paper['beat_close_pct']:g}%" if paper['beat_close_pct'] is not None else '')})

  day_tabs = []
  for d in days:
    n = len(d['games'])
    finals = sum(1 for g in d['games'] if g.get('status') == 'Final')
    try:
      label = datetime.strptime(d['date'], '%Y-%m-%d').strftime('%a')
    except ValueError:
      label = d['date']
    if d['date'] == today:
      label += ' · today'
    day_tabs.append({'date': d['date'], 'label': label,
                     'n': f'{n} final' if finals == n else str(n)})

  kicks = sorted(g['kick'] for g in day_games if g['kick'])
  span = ''
  if kicks:
    k0, k1 = datetime.fromisoformat(kicks[0]), datetime.fromisoformat(kicks[-1])
    span = k0.strftime('%-I:%M') + ('' if k0 == k1 else '–' + k1.strftime('%-I:%M %p'))
  try:
    day_title = datetime.strptime(day, '%Y-%m-%d').strftime('%A, %B %-d')
  except ValueError:
    day_title = day

  return {
    'sport': 'NFL', 'season': season, 'week': wk, 'day': day, 'day_title': day_title,
    'span': span, 'days': day_tabs, 'games': day_games,
    'targets': [{'id': g['id'], 'game': f"{g['away']} @ {g['home']}", 'time': g['time'],
                 'side': g['side_label'], 'edge': round(abs(g['comp']), 1)} for g in targets],
    'avoids': [{'id': g['id'], 'game': f"{g['away']} @ {g['home']}",
                'why': 'Model → ' + (g['home'] if (g['edges']['model'] or 0) > 0 else g['away'])
                       + ', sim → ' + (g['home'] if (g['edges']['sim'] or 0) > 0 else g['away'])}
               for g in avoids],
    'dogs': dogs, 'leaning': leaning, 'glance': glance,
    'heat': heat, 'smash': smash, 'walls': walls, 'pod': pod, 'outs': outs, 'rushers': rushers,
    'envs': [{'id': g['id'], 'game': f"{g['away']} @ {g['home']}", 'total': g['total'], 'tag': g['env']} for g in envs],
    'sims_missing': sum(1 for g in day_games if g['total'] is None),
  }


def _matchup_board(day):
  key = day or ''
  hit = _matchup_board_cache.get(key)
  if hit and time.time() - hit[0] < _MATCHUP_BOARD_TTL:
    return hit[1]
  # Another worker may already have built it (shared_cache is on disk).
  import shared_cache
  board = shared_cache.get(f'matchup_board:{key}', _MATCHUP_BOARD_TTL)
  if board is None:
    board = _build_nfl_matchup_board(day)
    shared_cache.put(f'matchup_board:{key}', board)
  _matchup_board_cache[key] = (time.time(), board)
  return board


@app.route('/stats/matchups')
def matchups_page():
  """The Ouija Board — every game on one NFL slate day read three ways
  (betting model, game sim, point differential) against the market's home
  spread. NFL only for now: it's the one sport with a daily game sim and
  defense-vs-position grades. Context, not picks."""
  board = _matchup_board(request.args.get('day'))
  resp = make_response(render_template('matchups.html', board=board, subnav_sport='NFL'))
  return _set_last_sport_cookie(resp, 'NFL')


_ouija_record_cache = {}  # season -> (ts, data)


def _ouija_record(season):
  hit = _ouija_record_cache.get(season)
  if hit and time.time() - hit[0] < 3600:
    return hit[1]
  import ouija_grading
  data = ouija_grading.grade_season(season)
  _ouija_record_cache[season] = (time.time(), data)
  return data


@app.route('/stats/matchups/record')
def matchups_record_page():
  """How the Ouija Board's reads have held up, week by week: player sim
  lines first, then matchup chips, then game verdicts. Rebuilt from stored
  point-in-time data by ouija_grading.py (cached an hour)."""
  season = request.args.get('season', type=int) or nfl_api._get_nfl_season()
  return render_template('matchups_record.html', r=_ouija_record(season), subnav_sport='NFL')


@app.route('/api/stats/matchups/record')
def api_matchups_record():
  season = request.args.get('season', type=int) or nfl_api._get_nfl_season()
  return jsonify(_ouija_record(season))


@app.route('/api/stats/matchups')
def api_matchups():
  """Same data as /stats/matchups, as JSON (grades, last-5 volume, sims)."""
  return jsonify(_matchup_board(request.args.get('day')))


@app.route('/cfb')
def cfb_schedule():
  from urllib.parse import urlencode as _urlencode

  week = request.args.get('week', type=int)
  week_ctx = cfb_api.build_week_schedule_context(week)
  _upsert_predictions(week_ctx['days'], 'CFB')
  _stamp_confidence_blend(week_ctx['days'], 'CFB')
  _stamp_movement(week_ctx['days'], 'CFB')
  _stamp_dow(week_ctx['days'], 'CFB')
  _attach_graded_results(week_ctx['days'], 'CFB')
  _mark_favorites(week_ctx['days'], 'CFB')

  # Weekly Recommendations — same edge-ranked list as the other non-MLB sports
  # (see _edge_recommendations), scoped to the displayed week.
  conferences = set()
  for day in week_ctx['days']:
    for game in day.get('games', []):
      for t in (game.get('home') or {}, game.get('away') or {}):
        if t.get('conference'):
          conferences.add(t['conference'])
  recommended = _edge_recommendations(week_ctx['days'], 'CFB')

  import odds_api as _oa
  odds_last_fetch = _oa.get_last_fetch_time()
  odds_next_fetch = _oa.get_next_fetch_time()

  resp = make_response(render_template('cfb_schedule.html', week_ctx=week_ctx, subnav_sport='CFB',
                         recommended=recommended, conferences=sorted(conferences),
                         odds_last_fetch=odds_last_fetch,
                         odds_next_fetch=odds_next_fetch))
  return _set_last_sport_cookie(resp, 'CFB')

@app.route('/cfb/game/<game_id>')
def cfb_game_detail_page(game_id):
  detail = cfb_game_detail.build_game_detail(game_id)
  if not detail:
    return redirect(url_for('cfb_schedule'))

  game, _season, week = cfb_game_detail.find_game(game_id)


  import odds_api as _oa
  panel = ml_factors_panel(game) if game else None

  return render_template('game_detail.html', detail=detail, game=game, week=week,
                          subnav_sport='CFB',
                          schedule_endpoint='cfb_schedule',
                          odds_last_fetch=_oa.get_last_fetch_time(),
                          ml_panel=panel, splits=_similar_games_splits(detail))

@app.route('/api/refresh-stats/stream')
def api_refresh_stats_stream():
    """SSE stream: clears the MLB stats cache, fetches every data source in order,
    and reports each step to the browser in real time."""
    from flask import stream_with_context, Response as _Resp
    import mlb_api as _mlb
    import statcast_api as _sc
    import fangraphs_api as _fg
    import json as _json

    def _sse(step, status):
        return f"data: {_json.dumps({'step': step, 'status': status})}\n\n"

    def generate():
        try:
            yield _sse('Clearing stats cache', 'running')
            _mlb._cache.clear()
            yield _sse('Stats cache cleared', 'done')

            yield _sse('Fetching today\'s MLB schedule', 'running')
            _mlb._get_schedule_raw()
            yield _sse('Schedule loaded', 'done')

            yield _sse('Fetching recent team data & standings', 'running')
            _mlb._get_recent_data()
            _mlb._get_team_era_map()
            _mlb._get_standings_splits()
            yield _sse('Team data & standings loaded', 'done')

            yield _sse('Fetching Statcast metrics', 'running')
            _sc.get_pitcher_statcast()
            _sc.get_team_statcast()
            _sc.get_team_batting_splits()
            try:
                _sc.get_pitcher_metrics()
            except Exception:
                pass
            yield _sse('Statcast metrics loaded', 'done')

            yield _sse('Fetching FanGraphs pitcher data', 'running')
            try:
                _fg.get_pitcher_xfip()
                yield _sse('FanGraphs data loaded', 'done')
            except Exception:
                yield _sse('FanGraphs unavailable — skipped', 'done')

            yield _sse('Building game models', 'running')
            schedule = _mlb.build_schedule_context()
            yield _sse('Game models computed', 'done')

            yield _sse('Saving predictions to database', 'running')
            with app.app_context():
                _upsert_predictions(schedule, 'MLB')
                _recompute_omen_weights('MLB')
                _recompute_team_bias('MLB')
                _recompute_unified_rank_stats('MLB')
                _recompute_movement_profiles('MLB')
                _recompute_movement_weights('MLB')
            yield _sse('Database updated', 'done')

            yield _sse('', 'complete')
        except Exception as exc:
            yield _sse(f'Error: {exc}', 'error')

    return _Resp(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/refresh-odds', methods=['POST'])
def api_refresh_odds():
    """Quick POST used by the sync button (Dashboard and sport pages) — clears
    odds cache and redirects back to wherever the button was clicked from."""
    import odds_api as _oa
    _oa._cache.clear()
    next_url = request.form.get('next', '').strip()
    if next_url and next_url.startswith('/') and not next_url.startswith('//'):
        return redirect(next_url)
    return redirect(url_for('index'))


@app.route('/api/refresh-odds/stream')
def api_refresh_odds_stream():
    """SSE stream: clears the odds cache, rebuilds recommendations (which
    re-fetches fresh ESPN/DraftKings odds along the way), and reports each
    step in real time."""
    from flask import stream_with_context, Response as _Resp
    import mlb_api as _mlb
    import odds_api as _oa
    import json as _json, os as _os

    def _sse(step, status):
        return f"data: {_json.dumps({'step': step, 'status': status})}\n\n"

    def generate():
        try:
            yield _sse('Clearing odds cache', 'running')
            for k in list(_oa._cache.keys()):
                if k.startswith('odds_'):
                    del _oa._cache[k]
            try:
                fc = _oa._fc_load()
                for k in list(fc.keys()):
                    if k.startswith('odds_'):
                        fc[k]['ts'] = 0
                _os.makedirs(_os.path.dirname(_oa._CACHE_FILE), exist_ok=True)
                with open(_oa._CACHE_FILE, 'w') as f:
                    _json.dump(fc, f)
            except Exception:
                pass
            yield _sse('Odds cache cleared', 'done')

            yield _sse('Rebuilding game recommendations', 'running')
            schedule = _mlb.build_schedule_context()
            with app.app_context():
                _upsert_predictions(schedule, 'MLB')
            yield _sse('Recommendations updated', 'done')

            yield _sse('', 'complete')
        except Exception as exc:
            yield _sse(f'Error: {exc}', 'error')

    return _Resp(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/backfill/stream')
def api_backfill_stream():
    """SSE stream: runs the 2026 backfill inline and reports each phase in real time."""
    from flask import stream_with_context, Response as _Resp
    import json as _json

    def _sse(step, status):
        return f"data: {_json.dumps({'step': step, 'status': status})}\n\n"

    def generate():
        try:
            import backfill_2026 as _bf
            from bootstrap_2024 import fetch_team_abbrevs

            yield _sse('Fetching completed 2026 games from MLB API', 'running')
            games = _bf.fetch_completed_games(2026)
            yield _sse(f'Fetched {len(games)} completed games', 'done')

            # A finished game keeps the prediction it already has: only its
            # outcome is written here. New games are scored from stats as of
            # the day before each game (backfill_2026.point_in_time_scorer).
            # This used to fetch season-to-date stats once and re-score every
            # finished game with them, which leaked later-season results into
            # old predictions: the 2026-09-07 run made MLB look like it beat
            # the market (+29% on edge>=8 short dogs) when live-scored games
            # after it ran -24.7%.
            with app.app_context():
                existing_keys = set(
                    db.session.query(
                        GamePrediction.game_date, GamePrediction.home_team, GamePrediction.away_team
                    ).filter_by(sport='MLB').all()
                )
            new_games = [g for g in games
                         if (g['game_date'], g['home_name'], g['away_name']) not in existing_keys]
            yield _sse(f'{len(new_games)} new games to score, '
                       f'{len(games) - len(new_games)} already recorded (outcomes only)', 'done')

            if new_games:
                yield _sse('Loading point-in-time stats for new game dates', 'running')
                # All completed games, not just new ones: fatigue and bullpen
                # usage look back at the days before each new game.
                _team, degraded_dates = _bf.point_in_time_scorer(games, fetch_team_abbrevs(), 2026)
                yield _sse('Point-in-time scorer ready', 'done')

            yield _sse(f'Writing {len(games)} games to database', 'running')
            import mlb_model as _mlb_model
            inserted = updated = skipped_err = 0
            from datetime import datetime as _dt, timezone as _tz
            now = _dt.now(_tz.utc)

            with app.app_context():
                for g in games:
                    try:
                        pred = GamePrediction.query.filter_by(
                            sport='MLB', game_date=g['game_date'],
                            home_team=g['home_name'], away_team=g['away_name'],
                        ).first()
                        is_new = pred is None
                        if is_new:
                            pred = GamePrediction(
                                sport='MLB', game_date=g['game_date'],
                                game_time_utc=g['game_time'],
                                home_team=g['home_name'], away_team=g['away_name'],
                            )
                            db.session.add(pred)
                            inserted += 1
                            result = _mlb_model.predict(_team(g, 'home'), _team(g, 'away'),
                                                        game_time_utc=g['game_time'])
                            pred.home_prob    = result['home_prob']
                            pred.away_prob    = result['away_prob']
                            pred.factors_json = _json.dumps(result['factors'])
                        else:
                            updated += 1

                        pred.home_won      = g['home_won']
                        pred.home_score    = g['home_score']
                        pred.away_score    = g['away_score']
                        pred.outcome_set_at = now
                        _fav = (pred.home_prob or 0.5) >= 0.5
                        _po  = pred.home_odds if _fav else pred.away_odds
                        if _po:
                            try:
                                _o = int(_po)
                                _pft = _o / 100.0 if _o > 0 else 100.0 / (-_o)
                                pred.pick_roi = round(_pft if (_fav == g['home_won']) else -1.0, 4)
                            except (TypeError, ValueError):
                                pass
                    except Exception as e:
                        skipped_err += 1
                db.session.commit()

            if new_games and degraded_dates:
                yield _sse(f'! FanGraphs returned no data for {len(degraded_dates)} date(s) — '
                           f'those new games were scored without xFIP/SIERA/K%/BB%/SwStr%', 'done')
            yield _sse(
                f'Database updated — {inserted} new games scored, {updated} outcomes refreshed'
                + (f', {skipped_err} errors' if skipped_err else ''),
                'done'
            )

            yield _sse('Refitting Platt scaler & omen weights', 'running')
            with app.app_context():
                _refit_mlb_platt()
                _recompute_omen_weights('MLB')
                _recompute_team_bias('MLB')
                _recompute_unified_rank_stats('MLB')
                _recompute_movement_profiles('MLB')
                _recompute_movement_weights('MLB')
                _recompute_consensus_calibration('MLB')
            yield _sse('Model calibration updated', 'done')

            yield _sse('', 'complete')
        except Exception as exc:
            yield _sse(f'Error: {exc}', 'error')

    return _Resp(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/repair/pick-roi', methods=['POST'])
def api_repair_pick_roi():
    """Recompute pick_roi for all resolved games where it's wrong or missing."""
    from flask import jsonify
    repaired = skipped = 0
    preds = GamePrediction.query.filter(
        GamePrediction.home_won.isnot(None),
        GamePrediction.home_odds.isnot(None),
        GamePrediction.away_odds.isnot(None),
        GamePrediction.home_prob.isnot(None),
    ).all()
    for pred in preds:
        fav_home  = pred.home_prob >= 0.5
        pick_odds = pred.home_odds if fav_home else pred.away_odds
        try:
            o = int(pick_odds)
            profit = o / 100.0 if o > 0 else 100.0 / (-o)
            model_won  = fav_home == bool(pred.home_won)
            correct    = round(profit if model_won else -1.0, 4)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if pred.pick_roi is None or abs(pred.pick_roi - correct) > 0.0001:
            pred.pick_roi = correct
            repaired += 1
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'commit failed'}), 500
    return jsonify({'repaired': repaired, 'skipped': skipped, 'total': len(preds)})


@app.route('/api/nfl/live-scores')
def api_nfl_live_scores():
    """Powers the auto-updating score/quarter/clock on the /nfl schedule
    page's game cards (see _schedule_live_poll.html). Keyed by game_key,
    same key the cards render with (id="gc-<game_key>")."""
    from flask import jsonify
    return jsonify(nfl_api.get_live_game_states())


@app.route('/api/cfb/live-scores')
def api_cfb_live_scores():
    """Powers the auto-updating score/clock on the /cfb schedule page's
    game cards — see api_nfl_live_scores() above."""
    from flask import jsonify
    return jsonify(cfb_api.get_live_game_states())


@app.route('/api/nba/live-scores')
def api_nba_live_scores():
    """Powers the auto-updating score/clock on the /nba schedule page's
    game cards — see api_nfl_live_scores() above."""
    from flask import jsonify
    return jsonify(nba_api.get_live_game_states())


@app.route('/api/nba/game/<event_id>/boxscore')
def api_nba_game_boxscore(event_id):
    """Full live/final per-player box score for the schedule page's game
    detail panel — fetched on demand when the game card is expanded, not on
    every page load. See api_mlb_game_boxscore() above."""
    box = nba_api.get_game_boxscore(event_id)
    if not box:
        return jsonify({'error': 'not found'}), 404
    return jsonify(box)


@app.route('/api/cbb/live-scores')
def api_cbb_live_scores():
    """Powers the auto-updating score/clock on the /cbb schedule page."""
    return jsonify(cbb_api.get_live_game_states())

@app.route('/api/wnba/live-scores')
def api_wnba_live_scores():
    """Powers the auto-updating score/clock on the /wnba schedule page's
    game cards — see api_nfl_live_scores() above."""
    from flask import jsonify
    return jsonify(wnba_api.get_live_game_states())


@app.route('/api/nhl/live-scores')
def api_nhl_live_scores():
    """Powers the auto-updating score/clock on the /nhl schedule page's
    game cards — see api_nfl_live_scores() above."""
    from flask import jsonify
    return jsonify(nhl_api.get_live_game_states())


@app.route('/api/mlb/live-scores')
def api_mlb_live_scores():
    """Powers the auto-updating score/inning/bases on the /mlb schedule
    page's game cards — see api_nfl_live_scores() above."""
    from flask import jsonify
    return jsonify(mlb_api.get_live_game_states())




@app.route('/api/mlb/game/<int:game_pk>/boxscore')
def api_mlb_game_boxscore(game_pk):
    """Trimmed current-game batting/pitching lines for the schedule page's per-card
    'Stats & analysis' panel — fetched on demand when a card is expanded, not on
    every page load."""
    box = mlb_api.get_game_boxscore(game_pk)
    if box is None:
        return jsonify({'error': 'not found'}), 404
    return jsonify(box)


@app.route('/api/lifeos/mlb/game/<int:game_pk>/boxscore')
def api_lifeos_mlb_game_boxscore(game_pk):
    """Same trimmed boxscore as /api/mlb/game/<id>/boxscore, gated for LifeOS the
    same way /api/lifeos/games is (shared-secret LIFEOS_API_TOKEN header)."""
    expected_token = os.environ.get('LIFEOS_API_TOKEN', '')
    provided_token = request.headers.get('X-LifeOS-Token', '')
    if not expected_token or provided_token != expected_token:
        return jsonify({'error': 'unauthorized'}), 401

    box = mlb_api.get_game_boxscore(game_pk)
    if box is None:
        return jsonify({'error': 'not found'}), 404
    return jsonify(box)


@app.route('/api/lifeos/games')
def api_lifeos_games():
    """
    Read-only feed for LifeOS (a separate app, /home/spooky/lifedb) — today's MLB/NFL
    games with live score, status, and DraftKings odds where available, so its Sports
    page can show a card per game instead of re-implementing its own score/odds
    fetching. Reuses the same cached get_live_scores()/get_odds_map() this app's own
    dashboard already calls, so it adds no extra load on MLB/ESPN beyond what's
    already happening — LifeOS just gets to read the result.

    No other endpoint in this app requires auth, but this one is reachable from
    outside this app's own dashboard, so it's gated on a shared-secret header
    (LIFEOS_API_TOKEN, set identically in both apps' .env — see docker-compose.yml).
    """
    expected_token = os.environ.get('LIFEOS_API_TOKEN', '')
    provided_token = request.headers.get('X-LifeOS-Token', '')
    if not expected_token or provided_token != expected_token:
        return jsonify({'error': 'unauthorized'}), 401

    import mlb_api as _mlb, nfl_api as _nfl
    import odds_api as _odds
    from odds_api import _normalize

    sport_param = request.args.get('sport', 'mlb,nfl')
    requested = {s.strip().lower() for s in sport_param.split(',') if s.strip()}

    games = []

    def _mlb_start_times():
        """
        get_live_scores() doesn't expose gameDate, but LifeOS's Today page needs a start
        time to rank an upcoming (not-yet-started) game — so this re-reads the same
        schedule payload get_live_scores() already fetched and cached (_get_schedule_raw
        is keyed by date + a 2-min TTL, so this is a cache hit, not a second live call).
        """
        times = {}
        try:
            data = _mlb._get_schedule_raw()
        except Exception:
            return times
        for date_obj in (data or {}).get('dates', []):
            for game in date_obj.get('games', []):
                h_name = game.get('teams', {}).get('home', {}).get('team', {}).get('name', '')
                a_name = game.get('teams', {}).get('away', {}).get('team', {}).get('name', '')
                if not h_name or not a_name:
                    continue
                times[f'{_normalize(h_name)}_{_normalize(a_name)}'] = game.get('gameDate')
        return times

    def _nfl_start_times():
        """Same idea as _mlb_start_times() — reuses nfl_api's own cache key so this is a
        cache hit, not a second call to ESPN."""
        times = {}
        try:
            today_str = _nfl._today_et()
            data = _nfl._cached_get(_nfl.ESPN_NFL, {}, f'nfl_scores_{today_str}', 120)
        except Exception:
            return times
        for event in (data or {}).get('events', []):
            comp = event.get('competitions', [{}])[0]
            names = {}
            for competitor in comp.get('competitors', []):
                side = competitor.get('homeAway', 'home')
                names[side] = competitor.get('team', {}).get('displayName', '')
            home, away = names.get('home', ''), names.get('away', '')
            if not home or not away:
                continue
            times[f'{_normalize(home)}_{_normalize(away)}'] = event.get('date')
        return times

    def _collect(sport_key, score_map, start_times):
        odds_map = {}
        try:
            odds_map = _odds.get_odds_map(sport_key)
        except Exception as e:
            print(f'[lifeos] odds fetch failed for {sport_key}: {e}', flush=True)

        for game_key, info in score_map.items():
            # game_key is "{normalized_home}_{normalized_away}" (odds_api._normalize
            # lowercases/strips accents but keeps spaces, so a single "_" cleanly
            # separates the two halves) — reused here only to look up odds/start time by
            # name, not for display (home_abbr/away_abbr below are the display identifiers).
            home_norm, _, away_norm = game_key.partition('_')
            odds = None
            try:
                odds = _odds.lookup_game_odds(odds_map, home_norm, away_norm)
            except Exception:
                pass

            games.append({
                'sport': sport_key,
                'homeTeam': info.get('home_abbr') or home_norm,
                'awayTeam': info.get('away_abbr') or away_norm,
                'status': info.get('status'),
                'homeScore': info.get('home_score'),
                'awayScore': info.get('away_score'),
                'period': info.get('period'),
                'startAt': start_times.get(game_key),
                'gamePk': info.get('game_pk') if sport_key == 'mlb' else None,
                'odds': {
                    'homeMoneyline': odds.get('home_best'),
                    'awayMoneyline': odds.get('away_best'),
                    'totalLine': odds.get('total_line'),
                    'overOdds': odds.get('over_odds'),
                    'underOdds': odds.get('under_odds'),
                } if odds else None,
            })

    if 'mlb' in requested:
        try:
            _collect('mlb', _mlb.get_live_scores(), _mlb_start_times())
        except Exception as e:
            print(f'[lifeos] mlb fetch failed: {e}', flush=True)
    if 'nfl' in requested:
        try:
            _collect('nfl', _nfl.get_live_scores(), _nfl_start_times())
        except Exception as e:
            print(f'[lifeos] nfl fetch failed: {e}', flush=True)

    return jsonify({'games': games, 'generatedAt': datetime.now(timezone.utc).isoformat()})


# ── Background cache warmer ───────────────────────────────────────────────────
# Keeps all three schedule caches pre-populated so page loads are instant.
# ── Discord score alerts ───────────────────────────────────────────────────────
# Omen Score alerting was removed here (Omen Score itself is still computed
# internally — Omen Score is partly derived from its component values —
# but it's no longer surfaced, tracked, or alerted on anywhere in this file).
_PREV_SCORES: dict = {}    # {game_key: {...snapshot...}} from last warmer run
_PREV_SCORES_LOCK = threading.Lock()
_SCORE_ALERT_THRESHOLD = 10   # minimum Omen Score delta to fire a movement alert
_UNF_HIGH_THRESHOLD    = 60   # unified score "high confidence" crossing alert


def _snapshot_reason_bits(prev, curr):
    """
    Build a human-readable list of "what actually changed" between two
    Omen Score snapshots of the same game, using the concrete underlying
    values (not the abstracted 0-1 component weights) — so a Discord alert
    can say *why* the score moved, not just that it did.

    Compares, in the order most likely to matter:
      1. Edge zone bucket   (e.g. '-2 to +5%' -> '+5 to +10%')
      2. Favorite/Dog status (pick flipped from market favorite to underdog, or back)
      3. Line movement % vs opening (continuous, always shown if available)
      4. Movement profile pattern (e.g. 'flat' -> 'late_sharp_for')
      5. Odds payout bucket (crossed a Kelly-multiplier threshold, e.g. -150)

    Returns a list of strings, already ordered; empty if nothing meaningfully
    changed (can happen if Omen Score moved from rounding/threshold noise
    alone, e.g. crossing bucket bounds by <1 point).
    """
    bits = []

    if prev.get('el') != curr.get('el') and curr.get('el'):
        bits.append(f"Edge zone: {prev.get('el', '—')} → **{curr.get('el')}**")

    if prev.get('fl') != curr.get('fl') and curr.get('fl') not in (None, '—'):
        bits.append(f"Market status: {prev.get('fl', '—')} → **{curr.get('fl')}**")

    plm, clm = prev.get('lm_pct'), curr.get('lm_pct')
    if clm is not None and (plm is None or abs(clm - plm) >= 0.5):
        prev_str = f"{plm:+.1f}%" if plm is not None else "—"
        bits.append(f"Line move vs open: {prev_str} → **{clm:+.1f}%**")

    if prev.get('mp') != curr.get('mp') and curr.get('mp'):
        bits.append(f"Movement pattern: {(prev.get('mp') or '—').replace('_', ' ')} → "
                    f"**{curr.get('mp').replace('_', ' ')}**")

    p_odds, c_odds = prev.get('odds'), curr.get('odds')
    if p_odds is not None and c_odds is not None:
        p_mult, c_mult = _odds_multiplier(p_odds), _odds_multiplier(c_odds)
        if p_mult != c_mult:
            bits.append(f"Odds: {p_odds:+d} → **{c_odds:+d}** (crossed a payout-weighting threshold)")

    return bits


def _check_unified_score_alerts(schedule, webhook_url: str) -> None:
    """Compare pre-game Omen Score to the previous warmer snapshot.
    Fires Discord embeds for:
      • Omen Score movement ±10+ (with a "why" breakdown — see
        _snapshot_reason_bits)
      • Omen Score first crossing 60 (high-confidence alert)
    """
    import requests as _req
    import odds_history
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo('America/New_York')

    if not webhook_url:
        return

    new_scores: dict = {}
    alerts: list = []

    for day in (schedule or []):
        for game in day.get('games', []):
            if game.get('status') != 'Preview':
                continue
            model = game.get('model')
            odds  = game.get('odds')
            if not model or not odds:
                continue

            home_obj  = game.get('home') or {}
            away_obj  = game.get('away') or {}
            hp, ap    = model.get('home_prob', 0.5), model.get('away_prob', 0.5)
            bet_side  = 'home' if hp >= ap else 'away'
            pick_abbr = home_obj.get('abbr', '') if bet_side == 'home' else away_obj.get('abbr', '')

            fj  = model.get('factors_json') or json.dumps(model.get('factors', []))
            h_odds = odds.get('home_best')
            a_odds = odds.get('away_best')
            # Omen Score is computed here purely as an internal input to
            # Omen Score (which is partly derived from its edge/fav-dog
            # component values) — the composite number itself is never
            # stored, compared, or surfaced below.
            td = _omen_score(hp, h_odds, a_odds, fj, sport='MLB', detail=True)

            # Compute Omen Score — needs opening → current line move
            line_move_val = 0.5  # neutral default
            lm_pct = None
            open_h = odds.get('opening_home')
            open_a = odds.get('opening_away')
            if open_h and open_a and h_odds and a_odds:
                vf_h_open, vf_a_open = _vig_free_implied(open_h, open_a)
                vf_h_curr, vf_a_curr = _vig_free_implied(h_odds, a_odds)
                if vf_h_open and vf_h_curr:
                    pick_open = vf_h_open if bet_side == 'home' else vf_a_open
                    pick_curr = vf_h_curr if bet_side == 'home' else vf_a_curr
                    lm_pct    = (pick_curr - pick_open) * 100
                    line_move_val = max(0.0, min(1.0, 0.5 + lm_pct / 10.0))

            game_start = None
            _utc_raw = game.get('game_time_utc', '')
            if _utc_raw:
                try:
                    game_start = datetime.fromisoformat(_utc_raw.replace('Z', '+00:00'))
                except Exception:
                    game_start = None
            movement_profile, _ = odds_history.classify_movement(
                'baseball_mlb', home_obj.get('name', ''), away_obj.get('name', ''),
                bet_side == 'home', game_start)
            movement_val = _movement_value(movement_profile, sport='MLB')
            pick_odds = h_odds if bet_side == 'home' else a_odds
            unified = _unified_score(td, line_move_val, movement_val, pick_odds)

            game_key = f"{away_obj.get('abbr', '')}@{home_obj.get('abbr', '')}"
            snapshot = {
                'unf': unified, 'el': td.get('el'), 'fl': td.get('fl'),
                'lm_pct': round(lm_pct, 1) if lm_pct is not None else None,
                'mp': movement_profile, 'odds': pick_odds,
            }
            new_scores[game_key] = snapshot

            try:
                dt = datetime.fromisoformat(
                    game.get('game_time_utc', '').replace('Z', '+00:00'))
                time_str = _fmt(dt.astimezone(_ET), '%-I:%M %p ET')
            except Exception:
                time_str = ''

            with _PREV_SCORES_LOCK:
                prev = _PREV_SCORES.get(game_key)

            if prev is not None:
                prev_unf  = prev.get('unf', unified)
                unf_delta = unified - prev_unf

                if abs(unf_delta) >= _SCORE_ALERT_THRESHOLD:
                    alerts.append({
                        'type': 'unf', 'game': game_key, 'pick': pick_abbr,
                        'prev': prev_unf, 'curr': unified, 'delta': unf_delta,
                        'why': _snapshot_reason_bits(prev, snapshot), 'time': time_str,
                        'odds': pick_odds,
                    })
                elif (prev_unf < _UNF_HIGH_THRESHOLD <= unified):
                    # Crossed into high-confidence zone without triggering movement alert
                    alerts.append({
                        'type': 'unf_high', 'game': game_key, 'pick': pick_abbr,
                        'prev': prev_unf, 'curr': unified, 'delta': unf_delta,
                        'why': _snapshot_reason_bits(prev, snapshot), 'time': time_str,
                        'odds': pick_odds,
                    })
            else:
                # First observation — fire if already high confidence
                if unified >= _UNF_HIGH_THRESHOLD:
                    alerts.append({
                        'type': 'unf_high', 'game': game_key, 'pick': pick_abbr,
                        'prev': None, 'curr': unified, 'delta': 0,
                        'why': [], 'time': time_str,
                        'odds': pick_odds,
                    })

    with _PREV_SCORES_LOCK:
        _PREV_SCORES.update(new_scores)

    for a in alerts:
        up = a['delta'] > 0
        t  = a['type']
        why_str = '\n'.join(f"• {b}" for b in a['why']) if a['why'] else ''

        if t == 'unf':
            title = f"{'📈' if up else '📉'} Pick Score Movement · MLB"
            desc  = (f"**{a['game']}** · Pick: **{a['pick']}**\n"
                     f"Pick Score: {a['prev']} → **{a['curr']}** ({a['delta']:+d}) {'↑' if up else '↓'}")
            if why_str:
                desc += f"\n\n**Why:**\n{why_str}"
            color = 0x4ade80 if up else 0xf87171

        else:  # unf_high
            prev_str = f"{a['prev']} → " if a['prev'] is not None else ''
            title = f"🎯 High Confidence Pick · MLB"
            desc  = (f"**{a['game']}** · Pick: **{a['pick']}**\n"
                     f"Pick Score: {prev_str}**{a['curr']}** (crossed {_UNF_HIGH_THRESHOLD})")
            if why_str:
                desc += f"\n\n**Why:**\n{why_str}"
            color = 0xfb923c  # orange

        if a['time']:
            desc += f"\n\nGame: {a['time']}"

        # High Confidence Pick alerts get a team-branded image card attached
        # (see discord_cards.py) — deliberately not the regular movement
        # alerts too, which would spam the channel with an image on every
        # ±10 move on a busy slate. Falls back to the plain text embed (still
        # sent either way) if image generation fails for any reason — a
        # broken card should never mean a missed alert.
        image_bytes = None
        if t == 'unf_high':
            try:
                import discord_cards
                matchup_line = a['game'].replace('@', ' @ ') + f", Pick: {a['pick']} ML"
                odds = a.get('odds')
                if odds:
                    try:
                        matchup_line += f" · {int(odds):+d}"
                    except (TypeError, ValueError):
                        pass
                image_bytes = discord_cards.render_score_move_card(
                    a['pick'], a['prev'], a['curr'], matchup_line, a['why'])
            except Exception as e:
                print(f'[unified-score-alert] card render failed: {e}', flush=True)

        try:
            import requests as _req
            embed = {'title': title, 'description': desc, 'color': color}
            if image_bytes:
                embed['image'] = {'url': 'attachment://score_move.png'}
                _req.post(webhook_url,
                          data={'payload_json': json.dumps({'embeds': [embed]})},
                          files={'files[0]': ('score_move.png', image_bytes, 'image/png')},
                          timeout=10)
            else:
                _req.post(webhook_url, json={'embeds': [embed]}, timeout=5)
        except Exception:
            pass


# Runs in a daemon thread — won't block shutdown.
# NOTE: works correctly with a single Gunicorn worker (1 process = 1 shared cache).

_SPORT_EMOJI = {'MLB': '⚾', 'NFL': '🏈', 'CFB': '🏈', 'NHL': '🏒', 'NBA': '🏀', 'WNBA': '🏀', 'CBB': '🏀'}
_SPORT_URL_PREFIX = {'MLB': 'mlb', 'NHL': 'nhl', 'NBA': 'nba', 'WNBA': 'wnba', 'CBB': 'cbb', 'NFL': 'nfl', 'CFB': 'cfb'}
# LAN/Tailscale address — set SITE_BASE_URL to override (e.g. a public domain)
# if one ever gets put in front of this. No trailing slash.
_SITE_BASE_URL = os.environ.get('SITE_BASE_URL', 'http://192.168.1.23:5034').rstrip('/')


def _game_detail_url(sport, game):
    """Link to this game's detail page (/<sport>/game/<id>) for Discord
    embeds — MLB's route key is the MLB Stats API gamePk (game['game_pk']),
    every other sport's is ESPN's game_id (game['game_id']); see each sport's
    game_detail.py find_game(). None if the sport/id isn't recognized."""
    prefix = _SPORT_URL_PREFIX.get(sport)
    gid = game.get('game_pk') if sport == 'MLB' else game.get('game_id')
    if not prefix or not gid:
        return None
    return f'{_SITE_BASE_URL}/{prefix}/game/{gid}'


def _schedule_game_status_map(schedule):
    """{game_key: status} for every game in a schedule (list of {'games':[...]}
    days), regardless of whether it's recommended — used by
    _check_recommended_list_changes to explain *why* a game dropped off the
    list (started/finished vs. fell below the edge/Kelly bar vs. vanished
    from the slate entirely)."""
    out = {}
    for day in (schedule or []):
        for game in day.get('games', []):
            home_obj = game.get('home') or {}
            away_obj = game.get('away') or {}
            home_abbr = home_obj.get('abbr') or home_obj.get('abbrev') or home_obj.get('name', '?')[:3].upper()
            away_abbr = away_obj.get('abbr') or away_obj.get('abbrev') or away_obj.get('name', '?')[:3].upper()
            out[f'{away_abbr}@{home_abbr}'] = game.get('status', 'Preview')
    return out


def _collect_recommendations_for_sport(schedule, sport):
    """Currently-recommended bets for one sport, keyed by (game_key, market).
    MLB goes through _mlb_star_pick (ML-only — matches MLB's own
    Recommendations table, which is ML-specific); every other sport goes
    through _edge_recommendations (already the exact set/order behind that
    sport's on-site Recommended table, ML or Spread, Omen/Phantom-Score-
    sorted). Shared by the noon digest and the list-membership add/remove
    alert so both match what "Recommended" means on-site — no separate
    mirrored gate to keep in sync."""
    rec = {}

    if sport == 'MLB':
        import odds_history
        for day in (schedule or []):
            for game in day.get('games', []):
                if game.get('status', 'Preview') != 'Preview':
                    continue
                model = game.get('model')
                odds  = game.get('odds')
                if not model or not odds:
                    continue
                if not _mlb_star_pick(game):
                    continue
                home_obj  = game.get('home') or {}
                away_obj  = game.get('away') or {}
                home_abbr = home_obj.get('abbr') or home_obj.get('name', '?')[:3].upper()
                away_abbr = away_obj.get('abbr') or away_obj.get('name', '?')[:3].upper()
                hp, ap   = model.get('home_prob', 0.5), model.get('away_prob', 0.5)
                h_odds, a_odds = odds.get('home_best', 0), odds.get('away_best', 0)
                bet_side = 'home' if hp >= ap else 'away'
                fj       = model.get('factors_json') or json.dumps(model.get('factors', []))
                td       = _omen_score(hp, h_odds, a_odds, fj, sport='MLB', detail=True)
                lm = _line_move_pct(hp, h_odds, a_odds,
                                     odds.get('opening_home'), odds.get('opening_away'))
                lm_val = max(0.0, min(1.0, 0.5 + lm / 10.0)) if lm is not None else 0.5
                game_start = None
                _utc_raw = game.get('game_time_utc', '')
                if _utc_raw:
                    try:
                        game_start = datetime.fromisoformat(_utc_raw.replace('Z', '+00:00'))
                    except Exception:
                        game_start = None
                movement_profile, _ = odds_history.classify_movement(
                    'baseball_mlb', home_obj.get('name', ''), away_obj.get('name', ''),
                    bet_side == 'home', game_start)
                movement_val = _movement_value(movement_profile, sport='MLB')
                pick_odds = h_odds if bet_side == 'home' else a_odds
                unf       = _unified_score(td, lm_val, movement_val, pick_odds)
                pick_abbr = home_abbr if bet_side == 'home' else away_abbr
                opp_abbr  = away_abbr if bet_side == 'home' else home_abbr
                gt_utc, time_str = game.get('game_time_utc') or '', ''
                if gt_utc:
                    try:
                        time_str = _fmt(datetime.fromisoformat(gt_utc.replace('Z', '+00:00'))
                                         .astimezone(_ET), '%-I:%M %p')
                    except Exception:
                        pass
                game_key = f'{away_abbr}@{home_abbr}'
                rec[(game_key, 'ml')] = {
                    'pick': pick_abbr, 'opp': opp_abbr, 'market': 'ml',
                    'label': f'{pick_abbr} ML', 'odds': pick_odds, 'edge': None,
                    'ev_pct': None, 'score': unf, 'time': time_str,
                    'url': _game_detail_url('MLB', game),
                }
        return rec

    for entry in _edge_recommendations(schedule, sport, limit=9999):
        g = entry['game']
        home_obj  = g.get('home') or {}
        away_obj  = g.get('away') or {}
        home_abbr = home_obj.get('abbr') or home_obj.get('abbrev') or ''
        away_abbr = away_obj.get('abbr') or away_obj.get('abbrev') or ''
        game_key  = f'{away_abbr}@{home_abbr}'
        opp_abbr  = away_abbr if entry['pick_abbr'] == home_abbr else home_abbr
        gt_utc, time_str = g.get('game_time_utc') or '', ''
        if gt_utc:
            try:
                time_str = _fmt(datetime.fromisoformat(gt_utc.replace('Z', '+00:00'))
                                 .astimezone(_ET), '%-I:%M %p')
            except Exception:
                pass
        rec[(game_key, entry['market'])] = {
            'pick': entry['pick_abbr'], 'opp': opp_abbr, 'market': entry['market'],
            'label': entry['pick_label'], 'odds': entry['amer_odds'], 'edge': entry['edge'],
            'ev_pct': entry['ev_pct'], 'score': entry['omen_score'], 'time': time_str,
            'url': _game_detail_url(sport, g),
        }
    return rec


def _recommendation_reason(snap):
    """Human-readable 'why' string from a recommendation snapshot's edge/EV/
    score/odds — used for both the 'added' and 'removed' Discord alerts."""
    bits = []
    if snap.get('edge') is not None:
        bits.append(f"edge {snap['edge']:.1f}pts")
    if snap.get('ev_pct') is not None:
        bits.append(f"EV {snap['ev_pct']:+.1f}%")
    if snap.get('score') is not None:
        bits.append(f"score {snap['score']}")
    if snap.get('odds') is not None:
        try:
            bits.append(f"odds {int(snap['odds']):+d}")
        except (TypeError, ValueError):
            pass
    return ' · '.join(bits) if bits else '—'


# {(sport, game_key, market): snapshot} from the last warmer cycle, across
# every sport — lets _check_recommended_list_changes diff cycle-to-cycle.
_PREV_RECOMMENDED: dict = {}
_PREV_RECOMMENDED_LOCK = threading.Lock()
_RECOMMENDED_SEEDED = False   # False until the first cycle has run once, so
                               # process startup doesn't fire a wall of "added"
                               # alerts for every game already on the board.


def _check_recommended_list_changes(schedules_by_sport, webhook_url: str) -> None:
    """Fires a Discord alert the moment a bet newly clears (or falls out of)
    the live Recommended gate for ANY sport, with the underlying edge/EV/
    score/odds as the 'why' — complements _check_unified_score_alerts (which
    only tracks MLB's Omen Score *moving* on games already recommended)."""
    global _RECOMMENDED_SEEDED
    import requests as _req

    current, status_by_sport = {}, {}
    for sport, schedule in schedules_by_sport.items():
        for key, snap in _collect_recommendations_for_sport(schedule, sport).items():
            current[(sport,) + key] = snap
        status_by_sport[sport] = _schedule_game_status_map(schedule)

    with _PREV_RECOMMENDED_LOCK:
        prev   = dict(_PREV_RECOMMENDED)
        seeded = _RECOMMENDED_SEEDED
        _PREV_RECOMMENDED.clear()
        _PREV_RECOMMENDED.update(current)
        _RECOMMENDED_SEEDED = True

    if not seeded or not webhook_url:
        return  # first cycle ever, or alerts off — just seed state, no spam

    added   = [k for k in current if k not in prev]
    removed = [k for k in prev if k not in current]
    if not added and not removed:
        return
    print(f'[rec-list] {len(added)} added, {len(removed)} removed', flush=True)

    for sport, game_key, market in added:
        snap = current[(sport, game_key, market)]
        desc = (f"**{game_key}** · {sport} {market.upper()}\n"
                f"Pick: **{snap['label']}**\nWhy: {_recommendation_reason(snap)}")
        if snap.get('time'):
            desc += f"\n\nGame: {snap['time']}"
        if snap.get('url'):
            desc += f"\n[View game]({snap['url']})"
        try:
            _req.post(webhook_url, json={'embeds': [{
                'title': f"🆕 Added to Recommended · {sport}",
                'description': desc, 'color': 0x4ade80,
            }]}, timeout=5)
        except Exception:
            pass

    for sport, game_key, market in removed:
        snap   = prev[(sport, game_key, market)]
        status = status_by_sport.get(sport, {}).get(game_key)
        if status in ('Final', 'Live'):
            why = f"Game is now {status.lower()}."
        elif status is None:
            why = "Game is no longer on today's schedule."
        else:
            why = "No longer clears the edge/Kelly threshold."
        desc = (f"**{game_key}** · {sport} {market.upper()}\n"
                f"Pick: **{snap['label']}**\nWhy: {why} (was: {_recommendation_reason(snap)})")
        if snap.get('url'):
            desc += f"\n[View game]({snap['url']})"
        try:
            _req.post(webhook_url, json={'embeds': [{
                'title': f"➖ Removed from Recommended · {sport}",
                'description': desc, 'color': 0xf87171,
            }]}, timeout=5)
        except Exception:
            pass


def _send_daily_recommendations(schedules_by_sport, webhook_url: str) -> None:
    """Post the ranked list of recommended picks to Discord at noon ET —
    one embed per sport that currently has any, all in a single message.
    Only games clearing each sport's on-site Recommended gate (same source
    as _check_recommended_list_changes) — previously this was MLB-only."""
    import requests as _req
    print('[daily-picks] triggered', flush=True)
    if not webhook_url:
        print('[daily-picks] no webhook URL configured — skipping', flush=True)
        return

    today_str = _fmt(datetime.now(_ET), '%A, %b %-d')
    embeds = []
    for sport, schedule in schedules_by_sport.items():
        rec = _collect_recommendations_for_sport(schedule, sport)
        if not rec:
            continue
        rows_data = sorted(rec.values(), key=lambda r: -(r['score'] if r['score'] is not None else 0))

        header = f"{'PICK':<5}  {'OPP':<5}  {'MKT':<6}  {'ODDS':>5}  {'SC':>3}  TIME"
        sep    = '─' * len(header)
        lines  = [header, sep]
        for r in rows_data:
            odds_str = f"{int(r['odds']):+d}" if r['odds'] else '—'
            score_str = f"{r['score']}" if r['score'] is not None else '—'
            lines.append(f"{r['pick']:<5}  {r['opp']:<5}  {r['market'].upper():<6}  {odds_str:>5}  {score_str:>3}  {r['time']}")
        description = '```\n' + '\n'.join(lines) + '\n```'
        links = '\n'.join(f"[{r['pick']} vs {r['opp']}]({r['url']})" for r in rows_data if r.get('url'))
        if links:
            description += '\n' + links
        if len(description) > 3900:
            description = description[:3900] + '\n…```'

        embeds.append({
            'title':       f"{_SPORT_EMOJI.get(sport, '🎯')} {sport} Daily Picks · {today_str}",
            'description': description,
            'color':       0xFB4F14,
            'footer':      {'text': 'Recommended picks only · noon ET snapshot'},
        })

    if not embeds:
        print('[daily-picks] no Preview games earned a recommendation in any sport — message not sent', flush=True)
        return

    print(f'[daily-picks] building message with {len(embeds)} sport embed(s)', flush=True)
    try:
        # Discord caps a single message at 10 embeds — split into separate
        # messages if ever more than 10 sports feed this (not possible today
        # at 6, but cheap insurance against a silent drop if that changes).
        for i in range(0, len(embeds), 10):
            r = _req.post(webhook_url, json={'embeds': embeds[i:i + 10]}, timeout=10)
            print(f'[daily-picks] Discord response: {r.status_code}', flush=True)
    except Exception as e:
        print(f'[daily-picks] Discord POST failed: {e}', flush=True)


def _warm_all_caches(send_daily: bool = False, send_alerts: bool = True):
    # Snapshot purging disabled — keeping all odds_snapshot rows to build a real
    # sample for line-movement-profile analysis. Revisit once that data is old
    # enough to roll up into a per-game category instead of raw odds.
    #
    # send_alerts=False on the initial startup warm — a fresh process spinning
    # up shouldn't fire Discord movement alerts for state it's seeing for the
    # first time; those should only fire on the real timer-driven runs below.
    # NFL/CFB's actual schedule route (/nfl, /cfb) renders a full week via
    # build_week_schedule_context() — a different cache key than the single-day
    # build_schedule_context() this loop used to warm. That left the week
    # view's per-game summary/weather/injury prefetch uncached for every
    # non-today game, so real visitors still paid the cold-fetch cost. Warm
    # the week view instead so it matches what the route actually reads.
    schedules_by_sport = {}
    for name, fn, is_week in [('MLB', mlb_api.build_schedule_context, False),
                               ('NHL', nhl_api.build_schedule_context, False),
                               ('NFL', nfl_api.build_week_schedule_context, True),
                               ('CFB', cfb_api.build_week_schedule_context, True),
                               ('NBA', nba_api.build_schedule_context, False),
                               ('WNBA', wnba_api.build_schedule_context, False),
                               ('CBB', cbb_api.build_schedule_context, False)]:
        if not in_season(name):
            continue
        try:
            result = fn()
            schedule = result.get('days') if is_week else result
            if schedule:
                schedules_by_sport[name] = schedule
                with app.app_context():
                    _upsert_predictions(schedule, name)
                    if name == 'MLB' and send_alerts:
                        import discord_alerts
                        webhook = discord_alerts.should_send(Setting.query.first(), 'score_moves')
                        if webhook:
                            _check_unified_score_alerts(schedule, webhook)
        except Exception:
            pass

    # Discord: all-sport recommended-list alerts/digest — run once with every
    # sport's schedule collected above, so "Recommended" means the same thing
    # here as it does on each sport's own page (see _collect_recommendations_
    # for_sport). Kept outside the per-sport loop/try above since it needs
    # every sport's schedule at once, not one at a time.
    if schedules_by_sport and (send_alerts or send_daily):
        try:
            import discord_alerts
            with app.app_context():
                s = Setting.query.first()
                picks_webhook = discord_alerts.should_send(s, 'picks_changed')
                card_webhook  = discord_alerts.should_send(s, 'daily_card')
            if send_alerts and picks_webhook:
                _check_recommended_list_changes(schedules_by_sport, picks_webhook)
            if send_daily and card_webhook:
                _send_daily_recommendations(schedules_by_sport, card_webhook)
        except Exception:
            pass

    # Catch-up pass for the single-day sports (NHL/NBA/WNBA): build_schedule_
    # context() with no target_date always means "today" in ET, so a game
    # that goes Final after the last cron run of the day but before midnight
    # ET never gets seen again once the calendar flips — "today" becomes the
    # next date and the still-pending prediction from yesterday is orphaned.
    # Re-check the last 2 days explicitly so those get recorded on the very
    # next warm cycle instead of sitting pending indefinitely.
    from datetime import timedelta as _timedelta
    for name, fn in [('NHL', nhl_api.build_schedule_context),
                      ('NBA', nba_api.build_schedule_context),
                      ('WNBA', wnba_api.build_schedule_context),
                      ('CBB', cbb_api.build_schedule_context)]:
        with app.app_context():
            has_pending = db.session.query(GamePrediction.id).filter_by(
                sport=name, home_won=None).first() is not None
        if not has_pending:
            continue
        for delta in (1, 2):
            day_str = (datetime.now(_ET).date() - _timedelta(days=delta)).isoformat()
            try:
                schedule = fn(target_date=day_str)
                if schedule:
                    with app.app_context():
                        _upsert_predictions(schedule, name)
            except Exception:
                pass

    # Resolve MLB outcomes on every warm cycle (not just the 5am cron) so a
    # game that finalizes mid-day shows up in Recent Predictions right away
    # instead of sitting pending until the nightly resolver run.
    try:
        _resolve_pending_outcomes()
    except Exception:
        pass

    # NFL/CFB/NHL/NBA/WNBA resolve outcomes inline above via _upsert_predictions, so
    # recalibrate them here instead.
    for name in ('NFL', 'CFB', 'NHL', 'NBA', 'WNBA', 'CBB'):
        try:
            _recompute_all_calibration(name)
        except Exception:
            pass


def _warm_all_caches_noon():
    """Warmer run at noon — same as normal but also fires the daily picks message."""
    print('[scheduler] noon warmer fired — will send daily picks', flush=True)
    _warm_all_caches(send_daily=True)


def _check_finalized_games():
    """Runs every 20 min across every sport: fetch the current live
    schedule and feed it through _upsert_predictions() so a game that
    goes Final gets recorded within ~20 min instead of waiting for the
    2-hourly _warm_all_caches cron. Cheap — same schedule-builder calls
    the page routes already make, just on a tighter interval."""
    for name, fn, is_week in [('MLB',  mlb_api.build_schedule_context, False),
                               ('NHL',  nhl_api.build_schedule_context, False),
                               ('NBA',  nba_api.build_schedule_context, False),
                               ('WNBA', wnba_api.build_schedule_context, False),
                               ('CBB',  cbb_api.build_schedule_context, False),
                               ('NFL',  nfl_api.build_week_schedule_context, True),
                               ('CFB',  cfb_api.build_week_schedule_context, True)]:
        if not in_season(name):
            continue
        try:
            result = fn()
            schedule = result.get('days') if is_week else result
            if schedule:
                with app.app_context():
                    _upsert_predictions(schedule, name)
        except Exception:
            pass

    # Catch-up for NFL/CFB: nfl_api.get_current_week() (and, via ESPN's own
    # 'week.number', cfb_api.get_current_week() too) advances to the NEXT
    # week the moment every game in the current week has gone Final — see
    # get_current_week()'s docstring. That means the very game whose Final
    # triggers the advance gets polled one tick too early under the old
    # week number and is then fetched under the new week number forever
    # after, so build_week_schedule_context(week=None) never sees it again
    # and its outcome sits pending indefinitely (until someone happens to
    # browse back to that specific week). Re-check the previous week
    # explicitly whenever a prediction for that sport is still pending —
    # same pattern as the NHL/NBA/WNBA midnight-rollover catch-up below.
    for name, week_fn, sched_fn in [('NFL', nfl_api.get_current_week, nfl_api.build_week_schedule_context),
                                     ('CFB', cfb_api.get_current_week, cfb_api.build_week_schedule_context)]:
        with app.app_context():
            has_pending = db.session.query(GamePrediction.id).filter_by(
                sport=name, home_won=None).first() is not None
        if not has_pending:
            continue
        try:
            _, current_week = week_fn()
            if current_week > 1:
                schedule = sched_fn(week=current_week - 1).get('days')
                if schedule:
                    with app.app_context():
                        _upsert_predictions(schedule, name)
        except Exception:
            pass


# ── Nightly outcome resolver ──────────────────────────────────────────────────
# Fills in home_won / scores for GamePrediction rows that are still pending.
# Runs at 5 am ET — after the latest West Coast games (~midnight PT) are Final.
# Only resolves outcomes; use backfill_2026.py to re-score with new model weights.

def _resolve_pending_outcomes():
    """Fetch the last 3 days of Final MLB games and close any pending predictions."""
    import requests as _req
    from datetime import date, timedelta
    from zoneinfo import ZoneInfo

    _MLB_API = 'https://statsapi.mlb.com/api/v1'
    _ET = ZoneInfo('America/New_York')
    today_et = datetime.now(_ET).date()
    start    = (today_et - timedelta(days=3)).isoformat()
    end      = today_et.isoformat()

    try:
        r = _req.get(f'{_MLB_API}/schedule', params={
            'sportId': 1, 'gameType': 'R',
            'startDate': start, 'endDate': end,
            'hydrate': 'linescore,teams',
        }, timeout=15)
        r.raise_for_status()
        dates = r.json().get('dates', [])
    except Exception:
        return

    now = datetime.now(timezone.utc)
    resolved = 0
    with app.app_context():
        for day in dates:
            for game in day.get('games', []):
                if game.get('status', {}).get('abstractGameState') != 'Final':
                    continue
                home = game.get('teams', {}).get('home', {})
                away = game.get('teams', {}).get('away', {})
                h_name   = home.get('team', {}).get('name', '')
                a_name   = away.get('team', {}).get('name', '')
                game_date = day.get('date', '')
                try:
                    h_score = int(home.get('score') or -1)
                    a_score = int(away.get('score') or -1)
                except (TypeError, ValueError):
                    continue
                if h_score < 0 or a_score < 0 or not game_date:
                    continue

                pred = GamePrediction.query.filter_by(
                    sport='MLB',
                    game_date=game_date,
                    home_team=h_name,
                    away_team=a_name,
                    home_won=None,
                ).first()
                if pred is not None:
                    pred.home_won       = (h_score > a_score)
                    pred.home_score     = h_score
                    pred.away_score     = a_score
                    pred.outcome_set_at = now
                    resolved += 1

        # Purge predictions that are still pending after 1+ days — these are
        # postponed, cancelled, or otherwise never going Final.
        cutoff = (today_et - timedelta(days=1)).isoformat()
        stale = (GamePrediction.query
                 .filter(GamePrediction.sport == 'MLB',
                         GamePrediction.home_won.is_(None),
                         GamePrediction.game_date < cutoff)
                 .all())
        purged = len(stale)
        for p in stale:
            # Postponed/cancelled: void its ungraded paper picks too.
            PaperPick.query.filter_by(sport='MLB', game_date=p.game_date, home_team=p.home_team,
                                      away_team=p.away_team, result=None).delete()
            db.session.delete(p)

        if resolved or purged:
            try:
                db.session.commit()
                if resolved:
                    print(f'[outcome-resolver] resolved {resolved} pending predictions', flush=True)
                    _refit_mlb_platt()
                    _recompute_all_calibration('MLB')
                if purged:
                    print(f'[outcome-resolver] purged {purged} stale pending predictions', flush=True)
            except Exception:
                db.session.rollback()

        try:
            _settle_all_paper_picks()
        except Exception as e:
            print(f'[outcome-resolver] paper-pick settle failed: {e}', flush=True)


def _recompute_market_anchor(sport):
    """Refit how much of the model's disagreement with DraftKings an
    anchored sport publishes (market_anchor.py). Uses the model's raw number
    (model_raw_prob; home_prob on rows from before anchoring existed)."""
    if not market_anchor.is_anchored(sport):
        return
    with app.app_context():
        resolved = GamePrediction.query.filter(
            GamePrediction.sport == sport,
            GamePrediction.home_won.isnot(None),
            GamePrediction.home_prob.isnot(None),
            GamePrediction.home_odds.isnot(None),
            GamePrediction.away_odds.isnot(None),
        ).all()
    records = []
    for p in resolved:
        vf_h, _ = _vig_free_implied(p.home_odds, p.away_odds)
        if vf_h is None:
            continue
        raw = p.model_raw_prob if p.model_raw_prob is not None else p.home_prob
        records.append((raw, vf_h, bool(p.home_won)))
    prior = market_anchor.PRIOR_WEIGHT[sport]
    weight, fitted, n = market_anchor.fit_weight(records, prior)
    market_anchor.save_snapshot(sport, weight, fitted, n)
    print(f'[market-anchor] {sport}: weight {weight:.3f} (fit {fitted}, prior {prior}, n={n})', flush=True)


def _recompute_all_calibration(sport):
    """Run every sport-generic calibration/weighting pass for one sport.
    Mirrors the MLB-only block that used to be duplicated at each call site —
    safe to call for sports with few/no resolved games (each recompute_*
    function no-ops below its own minimum sample size)."""
    _recompute_omen_weights(sport)
    _recompute_spread_omen_weights(sport)
    _recompute_team_bias(sport)
    _recompute_market_edge_shrink(sport)
    _recompute_market_anchor(sport)
    _recompute_unified_rank_stats(sport)
    _recompute_movement_profiles(sport)
    _recompute_movement_weights(sport)
    _recompute_movement_stats(sport)
    _recompute_spread_movement_profiles(sport)
    _recompute_spread_movement_stats(sport)
    _recompute_dow_stats(sport)
    _recompute_spread_dow_stats(sport)
    _recompute_consensus_calibration(sport)
    _recompute_prob_calibration(sport)
    # Must run after _recompute_unified_rank_stats/_recompute_prob_calibration
    # above — it reads both to reconstruct each sport's blended confidence
    # distribution (see _historical_confidence_values's docstring).
    _recompute_confidence_tiers(sport)
    _recompute_spread_confidence_tiers(sport)


def _load_all_calibration_snapshots():
    """Seeds every in-memory calibration global below from its last
    persisted snapshot (see _save_calib_snapshot/_load_calib_snapshot) —
    plain file reads, milliseconds total across every sport. Called
    synchronously at startup in place of _recompute_all_calibration(), which
    re-scans every resolved GamePrediction for every sport and used to be
    what made boot (and the first real requests, sharing the same process)
    slow. _recompute_all_calibration() still runs — just from the background
    warm cycle / hourly cron, same as every refresh after the first always
    has — so values here are "as of the last recompute", not stale forever.
    A target dict is left untouched (its recompute_* default) for a sport
    with no snapshot file yet, e.g. the very first boot ever."""
    targets = [
        ('cons_calib',              _CONS_CALIB,              _CONS_CALIB_LOCK),
        ('prob_calibration',        _PROB_CALIBRATION,        _PROB_CALIB_LOCK),
        ('confidence_tiers',        _CONFIDENCE_TIERS,        _CONFIDENCE_TIERS_LOCK),
        ('spread_confidence_tiers', _SPREAD_CONFIDENCE_TIERS, _SPREAD_CONFIDENCE_TIERS_LOCK),
        ('omen_weights',            _OMEN_WEIGHTS,             _OMEN_LOCK),
        ('spread_omen_weights',     _SPREAD_OMEN_WEIGHTS,      _OMEN_LOCK),
        ('unified_rank_stats',      _UNIFIED_RANK_STATS,       _UNIFIED_RANK_LOCK),
        ('movement_weights',        _MOVEMENT_WEIGHTS,         _MOVEMENT_LOCK),
        ('movement_stats',          _MOVEMENT_STATS,           _MOVEMENT_LOCK),
        ('spread_movement_stats',   _SPREAD_MOVEMENT_STATS,    _MOVEMENT_LOCK),
        ('dow_stats',               _DOW_STATS,                _MOVEMENT_LOCK),
        ('spread_dow_stats',        _SPREAD_DOW_STATS,         _MOVEMENT_LOCK),
    ]
    for name, target, lock in targets:
        snap = _load_calib_snapshot(name)
        if not snap:
            continue
        with lock:
            target.update(snap)
    print(f'[calib-snapshot] loaded {sum(1 for _, t, _ in targets if t)} '
          f'calibration dict(s) from disk', flush=True)


def _refit_mlb_platt():
    """Load resolved MLB predictions from DB and refit Platt scaler."""
    with app.app_context():
        records = [
            (p.home_prob, p.home_won)
            for p in GamePrediction.query.filter_by(sport='MLB').all()
            if p.home_prob is not None and p.home_won is not None
        ]
    mlb_model.fit_platt(records)


def _nba_stats_self_heal():
    """Re-walks the last few days and re-ingests any Final NBA game into
    the local stats warehouse (PlayerGameStat/TeamGameStat) — see
    nba_stats_backfill.backfill_recent()'s docstring for why this exists:
    nba_api.py's _build_game() ingests a game the moment it's built, but
    that only happens when something actually calls build_schedule_context()
    for that game's date (the page route, or a cron tick) — a game that
    finalizes while the container is down, mid-deploy, or during some
    other gap never gets a chance to be ingested on its own. Cheap
    (idempotent, 3 days of ESPN scoreboard calls) insurance so the
    warehouse doesn't quietly fall behind without anyone noticing."""
    try:
        import nba_stats_backfill
        nba_stats_backfill.backfill_recent(days=3)
    except Exception:
        pass


def _nfl_stats_self_heal():
    """Same idea as _nba_stats_self_heal() above, NFL side — re-walks the
    last couple of weeks (nfl_stats_backfill.backfill_recent()) and
    re-ingests anything Final into TeamGameStat, so a game that finalizes
    during downtime/deploy doesn't quietly leave a gap in the warehouse."""
    try:
        import nfl_stats_backfill
        nfl_stats_backfill.backfill_recent(weeks=2)
    except Exception:
        pass


def _cbb_stats_self_heal():
    """Men's college basketball: refreshes the last few days of cbb_rating's
    season cache (the rating fit's input) and re-ingests those finals into
    TeamGameStat — same downtime-gap insurance as the other sports' self-heal
    jobs, and it keeps the overnight rating fit current before anyone loads
    /cbb in the morning."""
    try:
        import cbb_stats_backfill
        cbb_stats_backfill.backfill_recent(days=3)
    except Exception:
        pass


def _wnba_stats_self_heal():
    """Same idea as _nba_stats_self_heal() above, WNBA side — re-walks the
    last few days (wnba_stats_backfill.backfill_recent()) and re-ingests
    anything Final, so a game that finalizes during downtime/deploy
    doesn't quietly leave a gap in the warehouse."""
    try:
        import wnba_stats_backfill
        wnba_stats_backfill.backfill_recent(days=3)
    except Exception:
        pass


def _nhl_stats_self_heal():
    """Same idea as _nba_stats_self_heal() above, NHL side — re-walks the
    last few days (nhl_stats_backfill.backfill_recent()) and re-ingests
    anything Final, so a game that finalizes during downtime/deploy
    doesn't quietly leave a gap in the warehouse."""
    try:
        import nhl_stats_backfill
        nhl_stats_backfill.backfill_recent(days=3)
    except Exception:
        pass


def _simulate_nfl_week():
    """Daily background job: runs nfl_game_simulator.simulate_week() for
    the current NFL week and persists results to NflSimResult (see that
    model's class docstring for why this can't just run on a page
    request — a full-slate simulation at a useful draw count takes
    minutes). Scheduled after the stats self-heal / news-ingestion jobs
    above so the usage-share and injury data it reads is already caught
    up for the day. Off-season / bye-week-only weeks naturally produce
    zero games from nfl_api and this is a no-op, same as the other
    self-heal jobs' own graceful-empty-case handling."""
    try:
        import nfl_game_simulator
        nfl_game_simulator.simulate_week()
    except Exception:
        pass


SNAPSHOT_LOOKAHEAD_HOURS = 6


GAME_TIME_ALERT_LEAD_MS = 3 * 3600 * 1000   # game-time heads-up this long before the act-by time


def _check_fantasy_lineups():
  """Every 5 minutes: Discord alerts for the user's ESPN lineups
  (espn_fantasy.py). (1) A starter is out, on IR, suspended or on bye
  before their game locks: names the best bench replacement and what it
  does to the win chance, or the best free agent when the bench can't
  cover. Once per (league, week, player, status), so Q -> Out at the
  inactives still alerts. (2) A questionable/doubtful starter needs
  something done before the news lands (a slot move that keeps a late
  backup open, or no backup at all): once per (league, week, player, kind),
  sent within GAME_TIME_ALERT_LEAD_MS of the act-by time."""
  import espn_fantasy
  if not espn_fantasy.config()['leagues']:
    return
  try:
    with app.app_context():
      season, _ = nfl_api.get_current_week()
      week, leagues = espn_fantasy.load_all(season, pickups=False)
      now_ms = int(time.time() * 1000)
      for lg in leagues:
        if lg.get('error'):
          continue
        for s in lg['swaps']:
          o, rep = s['out'], s['in']
          if not o or not o['out'] or o['locked']:
            continue
          why = 'on bye' if o['bye'] else {'OUT': 'ruled out', 'INJURY_RESERVE': 'on IR',
                                            'SUSPENSION': 'suspended'}.get(o['injury'], o['injury'].lower())
          desc = f"**{o['name']}** ({o['position']}, {o['team'] or 'FA'}) is {why} but in your lineup."
          if rep:
            desc += f"\nStart **{rep['name']}** ({rep['position']}, {rep['team']}, {rep['proj']} proj) instead."
            if s.get('win_after') is not None:
              desc += f"\nWin chance {s['win_before']:.0%} → {s['win_after']:.0%}."
          else:
            fa = espn_fantasy.free_agent_for(lg['id'], season, week, o['slot'], now_ms)
            desc += (f"\nNobody on your bench can fill that slot. Best free agent: **{fa['name']}** "
                     f"({fa['position']}, {fa['team']}, {fa['proj']} proj)." if fa
                     else "\nNobody on your bench can fill that slot: check waivers.")
          _send_alert('fantasy_lineup', {'embeds': [{
              'title': f"{lg['team_name']}: lineup change needed",
              'description': desc, 'url': lg['espn_url'], 'color': 0xFF7A1A,
              'footer': {'text': f"{lg['name']} · Week {week}"}}]},
              dedupe_key=f"ffl:{lg['key']}:{season}:{week}:{o['id']}:{'BYE' if o['bye'] else o['injury']}")
        for c in lg.get('game_time', []):
          n = _game_time_note(c, lambda s: f'**{s}**')
          if n['kind'] == 'covered' or not (0 < n['act_by_ms'] - now_ms <= GAME_TIME_ALERT_LEAD_MS):
            continue
          _send_alert('fantasy_lineup', {'embeds': [{
              'title': f"{lg['team_name']}: game-time decision",
              'description': n['text'], 'url': lg['espn_url'], 'color': 0xF2B33D,
              'footer': {'text': f"{lg['name']} · Week {week}"}}]},
              dedupe_key=f"ffl-gt:{lg['key']}:{season}:{week}:{c['player']['id']}:{n['kind']}")
  except Exception:
    app.logger.exception('fantasy lineup check failed')


def _snapshot_nfl_projections_job():
  """Every 15 minutes: refresh pregame projection snapshots while any NFL
  game kicks off within SNAPSHOT_LOOKAHEAD_HOURS, so the snapshot graded on
  /stats/matchups/record is from <=15 minutes before kickoff whether or not
  anyone opened the board or the Lab. Market lines come from GamePrediction,
  which the 5-minute cache warmer keeps current. No-op on non-game days."""
  try:
    with app.app_context():
      light = nfl_api.build_week_games_light(None)
      games = light['games']
      now = datetime.now(timezone.utc)
      soon = False
      for g in games:
        if g.get('status') != 'Preview' or not g.get('game_time_utc'):
          continue
        try:
          kick = datetime.fromisoformat(g['game_time_utc'].replace('Z', '+00:00'))
        except ValueError:
          continue
        if now <= kick <= now + timedelta(hours=SNAPSHOT_LOOKAHEAD_HOURS):
          soon = True
          break
      if not soon:
        return
      pool = nfl_fantasy.build_player_pool(games)
      if not pool:
        return
      nfl_fantasy.attach_sim_data(pool, light['season'], light['week'])
      nfl_fantasy.attach_combined(pool, _nfl_implied_points_by_team(games))
      _snapshot_nfl_projections(pool, games, light['season'], light['week'], force=True)
  except Exception:
    app.logger.exception('projection snapshot job failed')


def _simulate_nba_slate():
    """Daily background job: runs nba_game_simulator.simulate_slate() for
    today's NBA slate and persists results to NbaSimResult/NbaSimGame —
    NBA counterpart to _simulate_nfl_week(), same "can't run on a page
    request" reasoning (see NbaSimResult's class docstring, app.py). An
    off-season date or a date with no NBA games naturally produces zero
    games from nba_api and this is a no-op, same graceful-empty-case
    handling as every other self-heal job here."""
    try:
        import nba_game_simulator
        nba_game_simulator.simulate_slate()
    except Exception:
        pass


def _ingest_nfl_news():
    """Daily news-sentiment ingestion (nfl_news.py) — fetches ESPN's news
    JSON + the configured RSS feeds, matches to players/teams, scores, and
    persists. 48h lookback (vs. the ~24h gap between runs) so a missed day
    (restart, deploy) doesn't leave a gap — safe to overlap since
    nfl_stats_db.ingest_news_sentiment() dedupes by (source, url,
    player_id). Swallows exceptions same as the stats self-heal jobs below:
    a dead/renamed RSS feed or a transient fetch failure shouldn't take
    down the scheduler thread."""
    try:
        import nfl_news
        nfl_news.run(lookback_hours=48)
    except Exception:
        pass


def _ingest_cfb_news():
    """Daily CFB news-sentiment ingestion (cfb_news.py) — same engine as
    _ingest_nfl_news above (see news_ingest.py), restricted to FBS rosters
    (~124 teams) rather than every D1/D2/D3 program; a cold-cache run took
    ~50s in testing (ThreadPoolExecutor roster fan-out), still fine for a
    once-daily background job."""
    try:
        import cfb_news
        cfb_news.run(lookback_hours=48)
    except Exception:
        pass


def _ingest_nhl_news():
    """Daily NHL news-sentiment ingestion (nhl_news.py) — see
    _ingest_nfl_news's docstring for the shared engine/idempotence/
    exception-swallowing reasoning."""
    try:
        import nhl_news
        nhl_news.run(lookback_hours=48)
    except Exception:
        pass


def _ingest_nba_news():
    """Daily NBA news-sentiment ingestion (nba_news.py) — see
    _ingest_nfl_news's docstring for the shared engine/idempotence/
    exception-swallowing reasoning."""
    try:
        import nba_news
        nba_news.run(lookback_hours=48)
    except Exception:
        pass


def _ingest_wnba_news():
    """Daily WNBA news-sentiment ingestion (wnba_news.py) — see
    _ingest_nfl_news's docstring for the shared engine/idempotence/
    exception-swallowing reasoning."""
    try:
        import wnba_news
        wnba_news.run(lookback_hours=48)
    except Exception:
        pass


def _ingest_mlb_news():
    """Daily MLB news-sentiment ingestion (mlb_news.py) — see
    _ingest_nfl_news's docstring for the shared engine/idempotence/
    exception-swallowing reasoning."""
    try:
        import mlb_news
        mlb_news.run(lookback_hours=48)
    except Exception:
        pass


def _start_cache_warmer():
    from apscheduler.schedulers.background import BackgroundScheduler
    from zoneinfo import ZoneInfo

    scheduler = BackgroundScheduler(daemon=True)
    # Every 5 min, 7am-11pm ET (noon's minute-0 tick doubles as the
    # daily-picks run below). Odds now come from ESPN's unauthenticated
    # scoreboard API (DraftKings) instead of the quota-limited Odds API, so
    # there's no budget to pace around — this can run as often as the data
    # is worth refreshing.
    scheduler.add_job(loader_state.job('Odds and schedule refresh')(_warm_all_caches), 'cron',
                      hour='7-23', minute='*/5',
                      timezone='America/New_York', id='warm_caches')
    # Noon run: TS alerts + daily picks message
    scheduler.add_job(loader_state.job('Noon refresh and daily picks')(_warm_all_caches_noon), 'cron',
                      hour=12, minute=0,
                      timezone='America/New_York', id='warm_caches_noon')
    # Outcome resolver — 5 am ET daily (after all West Coast games are Final)
    scheduler.add_job(loader_state.job('Grading last night’s picks')(_resolve_pending_outcomes), 'cron',
                      hour=5, minute=0,
                      timezone=ZoneInfo('America/New_York'),
                      id='resolve_outcomes')
    # NBA stats warehouse self-heal — 5:15 am ET daily, right after the
    # outcome resolver above (same "after last night's games are all
    # Final" reasoning).
    scheduler.add_job(loader_state.job('NBA stats catch-up')(_nba_stats_self_heal), 'cron',
                      hour=5, minute=15,
                      timezone=ZoneInfo('America/New_York'),
                      id='nba_stats_self_heal')
    scheduler.add_job(loader_state.job('NFL stats catch-up')(_nfl_stats_self_heal), 'cron',
                      hour=5, minute=20,
                      timezone=ZoneInfo('America/New_York'),
                      id='nfl_stats_self_heal')
    scheduler.add_job(loader_state.job('WNBA stats catch-up')(_wnba_stats_self_heal), 'cron',
                      hour=5, minute=25,
                      timezone=ZoneInfo('America/New_York'),
                      id='wnba_stats_self_heal')
    scheduler.add_job(loader_state.job('CBB stats catch-up')(_cbb_stats_self_heal), 'cron',
                      hour=5, minute=40,
                      timezone=ZoneInfo('America/New_York'),
                      id='cbb_stats_self_heal')
    scheduler.add_job(loader_state.job('NHL stats catch-up')(_nhl_stats_self_heal), 'cron',
                      hour=5, minute=30,
                      timezone=ZoneInfo('America/New_York'),
                      id='nhl_stats_self_heal')
    # News-sentiment ingestion — 7 am ET daily, after the stats self-heal
    # block above so the warehouse it joins against (player/team game
    # stats) is already caught up for the morning. No retroactive history
    # exists for this one (nfl_news_backtest.py's own message says so) —
    # this is what actually starts that history accumulating.
    scheduler.add_job(loader_state.job('NFL news ingest')(_ingest_nfl_news), 'cron',
                      hour=7, minute=0,
                      timezone=ZoneInfo('America/New_York'),
                      id='nfl_news_ingest')
    # CFB/NHL/NBA/WNBA/MLB news-sentiment ingestion — staggered every 4
    # minutes after the NFL run above (same reasoning: after the 5 am
    # stats self-heal block so each one's own gamelog join target, where
    # it has one, is already caught up). CFB goes first and gets the
    # widest gap since its FBS-wide roster fan-out is the slowest of the
    # six (~50s cold-cache, confirmed in testing) — see _ingest_cfb_news.
    scheduler.add_job(loader_state.job('CFB news ingest')(_ingest_cfb_news), 'cron',
                      hour=7, minute=4,
                      timezone=ZoneInfo('America/New_York'),
                      id='cfb_news_ingest')
    scheduler.add_job(loader_state.job('NHL news ingest')(_ingest_nhl_news), 'cron',
                      hour=7, minute=10,
                      timezone=ZoneInfo('America/New_York'),
                      id='nhl_news_ingest')
    scheduler.add_job(loader_state.job('NBA news ingest')(_ingest_nba_news), 'cron',
                      hour=7, minute=14,
                      timezone=ZoneInfo('America/New_York'),
                      id='nba_news_ingest')
    scheduler.add_job(loader_state.job('WNBA news ingest')(_ingest_wnba_news), 'cron',
                      hour=7, minute=18,
                      timezone=ZoneInfo('America/New_York'),
                      id='wnba_news_ingest')
    scheduler.add_job(loader_state.job('MLB news ingest')(_ingest_mlb_news), 'cron',
                      hour=7, minute=22,
                      timezone=ZoneInfo('America/New_York'),
                      id='mlb_news_ingest')
    # NFL game-outcome simulation — 7:30 am ET daily, after the stats
    # self-heal block (needs a caught-up warehouse for usage shares) and
    # news ingestion above. Slow (minutes, not seconds — see NflSimResult's
    # class docstring) by design: this is exactly why it's a daily batch
    # job writing to a table instead of something /nfl/simulations computes
    # live.
    scheduler.add_job(loader_state.job('NFL week sim rerun')(_simulate_nfl_week), 'cron',
                      hour=7, minute=30,
                      timezone=ZoneInfo('America/New_York'),
                      id='nfl_simulate_week')
    # NBA game-outcome simulation — 7:45 am ET daily, same reasoning/
    # placement as the NFL job above (after stats self-heal + news
    # ingestion, before the cheap pace pre-warm below).
    scheduler.add_job(loader_state.job('NBA slate sim rerun')(_simulate_nba_slate), 'cron',
                      hour=7, minute=45,
                      timezone=ZoneInfo('America/New_York'),
                      id='nba_simulate_slate')
    # Pace-stats-only pre-warm — every 20 min, much more often than the full
    # warmer above since it's cheap (no DB writes) and the whole point is
    # shrinking the window a cold/expired pace cache can sit in.
    # App-wide finalized-game check — every 20 min across all 6 sports, so a
    # game that goes Final gets recorded well before the next 2-hourly
    # _warm_all_caches cron tick.
    scheduler.add_job(loader_state.job('Checking for finals')(_check_finalized_games), 'interval',
                      minutes=20, id='check_finalized_games')
    # Pregame projection snapshots for grading the combined projection —
    # every 15 min, but a no-op unless an NFL game kicks off within 6 hours.
    scheduler.add_job(loader_state.job('NFL projection snapshot')(_snapshot_nfl_projections_job), 'interval',
                      minutes=15, id='nfl_projection_snapshot')
    # ESPN fantasy lineups: starters ruled out or on bye (no-op until leagues are configured).
    scheduler.add_job(loader_state.job('Fantasy lineup check')(_check_fantasy_lineups), 'interval',
                      minutes=5, id='fantasy_lineup_check')
    scheduler.start()
    atexit.register(lambda: scheduler.shutdown(wait=False))

    # Load each calibration dict's last-persisted snapshot synchronously —
    # plain file reads, so the first page load already has real (if
    # slightly stale) Omen Score weights, grade adjustments, and confidence
    # tiers, without paying for the full re-scan _recompute_all_calibration
    # does (that used to run right here, synchronously, and was slow enough
    # to make early page loads after a restart visibly stall). Platt scaling
    # and the real recompute both still happen — just from the background
    # _startup() thread below, same as every refresh after the first always
    # has.
    _load_all_calibration_snapshots()

    # API cache warming and outcome resolution are slow (network calls) — run in background.
    def _startup():
        _warm_all_caches(send_alerts=False)
        _resolve_pending_outcomes()
        _nba_stats_self_heal()
        _nfl_stats_self_heal()
        _wnba_stats_self_heal()
        _cbb_stats_self_heal()
        _nhl_stats_self_heal()
        _refit_mlb_platt()
        for _sport in ('MLB', 'NFL', 'CFB', 'NHL', 'NBA', 'WNBA', 'CBB'):
            _recompute_all_calibration(_sport)
    threading.Thread(target=loader_state.job('Startup warm-up')(_startup), daemon=True, name='warm-startup').start()


_scheduler_lock_fh = None  # module-level so the held flock survives for the process's life


def _is_scheduler_leader():
    """True for exactly one gunicorn worker process in this container,
    using a non-blocking flock on a file under the shared /data volume —
    the APScheduler cron jobs and the background _startup() thread above do
    real network calls (odds fetches, ESPN scoreboards) and DB writes, so
    running them once per worker instead of once per container would
    multiply API usage and write contention by the worker count for no
    benefit (every worker reads the same calibration snapshots either way —
    see _load_all_calibration_snapshots). The OS releases the lock
    automatically when the holding process exits/dies, so a killed leader
    never wedges this permanently; the next restart's workers just race for
    it again."""
    import fcntl
    lock_path = os.path.join(os.path.dirname(_DB_PATH), '.scheduler.lock')
    try:
        fh = open(lock_path, 'w')
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    global _scheduler_lock_fh
    _scheduler_lock_fh = fh  # keep the fd open — closing it drops the lock
    return True


# Only start the warmer in the actual server process, not during testing or
# when Flask's dev-server reloader spawns a child process, and not when
# app.py is imported for its models/db by an offline script (e.g.
# backfill_2026.py, which sets DISABLE_STARTUP_TASKS before importing).
# Without this guard, importing app.py from a script spins up the full
# scheduler + live cache warming + a synchronous _recompute_team_bias() over
# whatever's currently in the DB — an expensive, unwanted side effect for a
# script that just wants the models, and the exact "recompute bias live on
# every backfill run" moving-target bug this guard exists to stop.
if (os.environ.get('WERKZEUG_RUN_MAIN') != 'false'
        and not os.environ.get('DISABLE_STARTUP_TASKS')):
    if _is_scheduler_leader():
        _start_cache_warmer()
    else:
        # A sibling worker already owns the scheduler/cache-warmer for this
        # container — still load the calibration snapshots that worker (or
        # a previous run) already wrote, so this worker's requests see real
        # numbers instead of empty defaults.
        _load_all_calibration_snapshots()
        print('[startup] scheduler/cache-warmer already owned by another worker — skipping', flush=True)


if __name__ == '__main__':
  app.run(host="0.0.0.0", port=int(os.environ.get('PORT', 5000)), debug=True)