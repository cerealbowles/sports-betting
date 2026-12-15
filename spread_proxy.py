"""
spread_proxy.py — Derives a rough model-implied point margin (and spread
cover probability) from the existing win-probability model, per sport. This
is NOT a real margin/spread model — we don't have one. It's a linear fit of
actual final margin against logit(model_home_prob), refit from the full
game_predictions history (instance/bets.db, 2022-2026 depending on sport).

Correlation with actual margin is real but modest and, in every sport,
weaker than the market's own closing spread (see the analysis run during
the ESPN odds backfill: model logit correlation 0.13-0.47 vs market
0.13-0.82 depending on sport). Treat this as "differs from market" framing,
not a sharper number — that's also why the card UI built on top of this
stays deliberately quiet (no glow, no "BEST EDGE" tag) for spread edges.

No equivalent exists for totals (O/U) — no sport model outputs any signal
about total runs/points/goals today, so there's nothing to fit here for
that market. That's a genuinely new model, not a derivation of this one.

Refit periodically as more backfilled history accumulates — these
coefficients are a one-time fit from the September 2026 backfill.
"""
import math

# {sport: (intercept, slope, sigma)} — actual_margin ≈ intercept + slope * logit(home_prob),
# sigma = residual std dev, used for the cover-probability normal approximation.
COEFFS = {
    'MLB':  (-0.2236, 2.5950, 4.543),
    'NFL':  ( 0.9042, 3.2622, 13.424),
    # CFB since 2026-10-31: live home_prob comes from cfb_model.predict_live,
    # which is sigmoid(points margin / MARGIN_SCALE), so the slope here is
    # MARGIN_SCALE and implied_margin returns that margin exactly; sigma is
    # the conference rating's walk-forward residual SD (15.5 in 2025-26).
    # CFB rows written before then hold legacy-model home_probs, whose
    # margin fit was (5.8699, 5.0698, 20.046) — see LEGACY_COEFFS.
    'CFB':  ( 0.0,    8.5,    15.5),
    'NHL':  ( 0.0702, 1.0996, 2.581),
    'NBA':  (-0.5258, 5.3636, 14.734),
    'WNBA': ( 0.2765, 6.1636, 12.967),
    # CBB: home_prob = sigmoid(rating margin / cbb_model.MARGIN_SCALE), so
    # this returns the rating margin exactly (same construction as CFB).
    'CBB':  ( 0.0,    6.10,   11.65),
}

# Coefficients that applied to a sport's game_predictions rows before its
# model changed what home_prob means — for replaying historical rows.
LEGACY_COEFFS = {
    'CFB': {'until': '2026-11-01', 'coeffs': (5.8699, 5.0698, 20.046)},
}


def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _coeffs(sport, game_date=None):
    """COEFFS for sport, or LEGACY_COEFFS' set when game_date (YYYY-MM-DD)
    predates that sport's model change. No game_date = current coefficients."""
    legacy = LEGACY_COEFFS.get(sport)
    if legacy and game_date and game_date < legacy['until']:
        return legacy['coeffs']
    return COEFFS.get(sport)


def implied_margin(sport, home_prob, game_date=None):
    """Model-implied home-team margin (positive = home wins by that much), or None
    if this sport has no fitted coefficients or home_prob is degenerate. Pass
    game_date when replaying a historical row (see LEGACY_COEFFS)."""
    coeffs = _coeffs(sport, game_date)
    if not coeffs or home_prob is None or not (0 < home_prob < 1):
        return None
    a, b, _ = coeffs
    logit = math.log(home_prob / (1 - home_prob))
    return a + b * logit


# Pull-toward-50% factor applied to cover_prob for sports outside
# VALIDATED_SPORTS. These sports' margin fit is a weak/unvalidated proxy (see
# the out-of-sample table below — NBA tested at 43.3% ATS, below break-even),
# so the raw normal-CDF number overstates how sure the proxy actually is.
# This doesn't change which side gets picked (sign is unchanged) or flat-unit
# ROI — it only keeps the displayed/graded confidence from claiming 65-75%
# on a signal that hasn't earned it. Revisit (or remove) once a sport clears
# enough live-graded games to either join VALIDATED_SPORTS or get its own
# real margin model.
UNVALIDATED_SHRINK = 0.35


# ±1.5 lines (NHL puck line, MLB run line): P(a team wins by 2+) =
# sigmoid(a + b * logit(p_win)), fit 2026-11-10 on both teams of every
# resolved game with a real moneyline (NHL 896, MLB 1,221), against the
# vig-free moneyline. Replaces the normal approximation for these lines
# because the margins are discrete with no ties (42% of NHL and 28% of MLB
# games end by exactly one): for NHL the normal curve gave the +1.5 side 3-10
# pts more than the market's own +1.5 price even when fed the market's
# moneyline, so every game "had edge" on the dog +1.5. Each fit tracks actual
# +1.5 cover rates within ~3-4 pts for dogs priced 30-50% (nearly all games),
# thinner below that. Fed the market moneyline, NHL lands ~1.3 pts and MLB
# ~0.3 pts from DraftKings' real ±1.5 prices.
ONE_AND_HALF_LINE = {
    'NHL': (-0.9491, 1.2236),
    'MLB': (-0.5887, 0.6868),
}


def one_and_half_cover(sport, home_prob, home_spread_line):
    """P(home covers a ±1.5 line) from P(home wins), or None when the sport
    has no ONE_AND_HALF_LINE fit or the line isn't ±1.5. Works whichever side
    home_prob favors, so a model that disagrees with the market on the
    favorite still gets a number."""
    coeffs = ONE_AND_HALF_LINE.get(sport)
    if not coeffs or home_prob is None or not (0 < home_prob < 1) or home_spread_line is None:
        return None
    a, b = coeffs

    def wins_by_two(p_win):
        return 1 / (1 + math.exp(-(a + b * math.log(p_win / (1 - p_win)))))

    if home_spread_line == -1.5:
        return wins_by_two(home_prob)
    if home_spread_line == 1.5:
        return 1 - wins_by_two(1 - home_prob)
    return None


def cover_prob(sport, home_prob, home_spread_line, game_date=None):
    """P(home team covers home_spread_line) per the proxy model, or None if
    unavailable. home_spread_line follows market convention (negative = home
    favored) — home covers when actual_margin > -home_spread_line."""
    # Not shrunk toward 50%: a ±1.5 line's fair price is nowhere near a coin
    # flip, so UNVALIDATED_SHRINK would bias toward the -1.5 side.
    pl = one_and_half_cover(sport, home_prob, home_spread_line)
    if pl is not None:
        return pl
    coeffs = _coeffs(sport, game_date)
    margin = implied_margin(sport, home_prob, game_date)
    if margin is None or home_spread_line is None:
        return None
    _, _, sigma = coeffs
    if sigma <= 0:
        return None
    prob = _phi((margin - (-home_spread_line)) / sigma)
    if not is_validated(sport):
        prob = 0.5 + (prob - 0.5) * UNVALIDATED_SHRINK
    return prob


# Out-of-sample cover accuracy per sport (fit COEFFS on the first 70% of each
# sport's resolved games chronologically, graded cover picks on the held-out
# last 30%; checked 2026-09-24 against instance/bets.db). Break-even at
# standard -110 is 52.4%:
#   MLB 58.5% (n=694 test)   NHL 62.4% (n=258) — looked validated; see below.
#   CFB 51.4% (n=36)   NFL 43.8% (n=33)   NBA 43.3% (n=268)   WNBA 46.4% (n=97)
#   — at or below a coin flip, and for CFB/NFL/WNBA the sample is also thin.
# These four keep collecting live-graded picks via spread_pick_roi/
# spread_covered every game (see app.py _upsert_predictions), so this set
# should be revisited once each sport clears a few hundred more graded games —
# it is not a permanent verdict, just where the evidence stands right now.
#
# Both removed 2026-11-10: those hit rates were graded against -110, but
# every stored spread price before ~Sep 2026 is a -110 placeholder, and on
# ±1.5 lines the real price is nowhere near that (NHL +1.5 runs about -200,
# a 67% break-even). At real prices the picks lose: NHL -1.8% on 144 games
# betting the +1.5 the old rule always chose, MLB 46.8% / -21.8% ROI on 77.
# Placeholder prices are harmless for -110 sports' standard spreads, but no
# sport has a spread record at real prices that clears break-even yet.
VALIDATED_SPORTS = set()


def is_validated(sport):
    """Whether this sport's spread proxy has actually beaten break-even
    out-of-sample, vs. just being fit-and-graded on the same historical data.
    Sports outside VALIDATED_SPORTS should be flagged low-confidence in the
    UI regardless of how far from 50% a given game's cover_prob lands —
    that number reflects the proxy's own certainty, not whether the proxy
    is any good for this sport."""
    return sport in VALIDATED_SPORTS
