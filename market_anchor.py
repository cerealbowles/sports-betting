"""
Anchor a sport's win probability to the DraftKings price.

The 2026-12-15 NFL diagnosis found the model's moneyline number carries no
information beyond DraftKings' (Brier 0.219 vs 0.208 on 203 live-scored
games; the best blend put ~0 weight on the model) and runs systematically
less extreme than the market, so its "edge" pointed at underdogs. Anchored
sports now publish

    logit(p) = logit(market) + w * (logit(model) - logit(market))

so the market is the starting point and the model only nudges it by the
share `w` its record has earned. `w` starts at a prior and is refit from
resolved games by app.py's _recompute_market_anchor(), which calls
fit_weight() and save_snapshot(). The raw model number is stored alongside
(GamePrediction.model_raw_prob) so every refit sees the model's own opinion,
not the anchored one.
"""
import json
import math
import os
from datetime import datetime, timezone

# Sports that publish an anchored probability, with their starting weight.
PRIOR_WEIGHT = {'NFL': 0.10}
MAX_WEIGHT = 0.5
# Credibility of the fitted weight: alpha = n / (n + PRIOR_GAMES). A season of
# NFL (~270 games) moves the weight a bit under halfway to the fit.
PRIOR_GAMES = 400

_DATA_DIR = os.path.dirname(os.environ.get('DB_PATH', '')) or \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance')
_SNAPSHOT_PATH = os.path.join(_DATA_DIR, 'market_anchor_snapshot.json')
_cache = {'mtime': None, 'payload': {}}


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _payload():
    # Re-read only when the file changes: the refit runs in one gunicorn
    # worker and the others pick it up on their next prediction.
    try:
        mtime = os.path.getmtime(_SNAPSHOT_PATH)
    except OSError:
        return {}
    if mtime != _cache['mtime']:
        try:
            with open(_SNAPSHOT_PATH) as f:
                _cache['payload'] = json.load(f)
        except (OSError, ValueError):
            _cache['payload'] = {}
        _cache['mtime'] = mtime
    return _cache['payload']


def is_anchored(sport):
    return sport in PRIOR_WEIGHT


def load_weight(sport):
    """Current weight on the model's disagreement, or the prior."""
    entry = _payload().get(sport) or {}
    try:
        return float(entry['weight'])
    except (KeyError, TypeError, ValueError):
        return PRIOR_WEIGHT.get(sport, 1.0)


def anchor(model_prob, market_prob, weight):
    """The published probability: the market, nudged toward the model."""
    if model_prob is None or market_prob is None:
        return model_prob
    return _sigmoid(_logit(market_prob) + weight * (_logit(model_prob) - _logit(market_prob)))


def fit_weight(records, prior):
    """Weight for (raw_model_prob, market_prob, home_won) records.

    Grid search for the weight in [0, MAX_WEIGHT] with the lowest log loss,
    then blended with `prior` by credibility. Never negative: a sport whose
    model points the wrong way is published as the market, not faded.
    Returns (weight, fitted, n)."""
    n = len(records)
    if not n:
        return prior, None, 0
    best_w, best_ll = 0.0, None
    for i in range(int(MAX_WEIGHT * 100) + 1):
        w = i / 100
        ll = 0.0
        for model_p, market_p, won in records:
            p = min(max(anchor(model_p, market_p, w), 1e-6), 1 - 1e-6)
            ll -= math.log(p if won else 1 - p)
        if best_ll is None or ll < best_ll:
            best_w, best_ll = w, ll
    alpha = n / (n + PRIOR_GAMES)
    return alpha * best_w + (1 - alpha) * prior, best_w, n


def save_snapshot(sport, weight, fitted, n):
    try:
        os.makedirs(_DATA_DIR, exist_ok=True)
        payload = dict(_payload())
        payload[sport] = {
            'weight':      round(weight, 4),
            'fitted':      fitted,
            'n':           n,
            'computed_at': datetime.now(timezone.utc).isoformat(),
        }
        tmp = _SNAPSHOT_PATH + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, _SNAPSHOT_PATH)
    except OSError as e:
        print(f'[market-anchor] failed to write snapshot: {e}', flush=True)
