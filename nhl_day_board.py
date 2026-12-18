"""
nhl_day_board.py — what each game card on the NHL day page (/nhl) shows.

The NFL week page's card (nfl_week_board.card) in hockey terms: W-L-OTL and
division place by points, DraftKings' win chance in the score column (a
team total means little in hockey), goals for and against per game with
league ranks, tonight's probable starting goalies, and headlines about
division races, back-to-backs, backup goalies and streaks.
"""
import nfl_week_board as wb

_TWO_WORD = ('Red Wings', 'Maple Leafs', 'Blue Jackets', 'Golden Knights')


def _nick(name):
    """'Detroit Red Wings' -> 'Red Wings', 'Ottawa Senators' -> 'Senators'."""
    name = name or ''
    return next((n for n in _TWO_WORD if name.endswith(n)), wb._nick(name))


def team_context(rows):
    """nfl_week_board.team_context over the NHL standings, plus division place
    by points (ties: fewer games played) and points itself."""
    ctx = wb.team_context(rows, {})
    by_div = {}
    for r in rows:
        by_div.setdefault(r.get('group'), []).append(r)
    for div, rs in by_div.items():
        rs.sort(key=lambda r: (-(r.get('pts') or 0), r.get('gp') or 0))
        for i, r in enumerate(rs, 1):
            c = ctx.get(r.get('abbr'))
            if c:
                c['place'] = f"{wb.ordinal(i)} {div}" if div else None
                c['div_place'] = i
                c['pts'] = r.get('pts')
                c['seed'] = c['clincher'] = None
    return ctx


def _win_pct(rec):
    """'13-2-2' (W-L-OTL) -> wins over games."""
    try:
        n = [int(x) for x in (rec or '').replace('–', '-').split('-')]
    except ValueError:
        return None
    return n[0] / sum(n) if len(n) >= 2 and sum(n) else None


def line_text(game):
    """'OTT -355 · O/U 5.5' from the game's DraftKings odds, or None."""
    o = game.get('odds') or {}
    ha, aa = o.get('home_best'), o.get('away_best')
    if ha is None or aa is None:
        return None
    home, away = game['home'].get('abbrev'), game['away'].get('abbrev')
    fav, price = (home, ha) if ha <= aa else (away, aa)
    total = f" · O/U {o['total_line']:g}" if o.get('total_line') is not None else ''
    return f"{fav} {price:+d}{total}"


def result_text(game):
    """For a final: who won against the moneyline, and the total.
    'OTT won as the -355 favorite · Under 5.5 by 1.5'."""
    o = game.get('odds') or {}
    sa, sh = wb._int(game['away'].get('score')), wb._int(game['home'].get('score'))
    if sa is None or sh is None or sa == sh or o.get('home_best') is None or o.get('away_best') is None:
        return None
    won_home = sh > sa
    winner = game['home' if won_home else 'away'].get('abbrev')
    price = o['home_best'] if won_home else o['away_best']
    other = o['away_best'] if won_home else o['home_best']
    side = f"{winner} won as the {price:+d} favorite" if price <= other else f"{winner} won as a {price:+d} underdog"
    tot = o.get('total_line')
    if tot is None:
        return side
    pts = sa + sh
    ou = 'Push on the total' if pts == tot else f"{'Over' if pts > tot else 'Under'} {tot:g} by {abs(pts - tot):g}"
    return f"{side} · {ou}"


def goalies(game, probables):
    """[{'abbr', 'name', 'note'}] for tonight's probable starters, the note
    saying confirmed/expected and when it isn't the team's games-started
    leader. None until ESPN posts probables."""
    out = []
    for side in ('away', 'home'):
        t = game.get(side) or {}
        p = probables.get(t.get('abbrev'))
        if not p:
            continue
        usual = (t.get('goalie') or {}).get('name')
        notes = [(p.get('status') or '').lower()] + ([f"not usual starter {usual.split(' ')[-1]}"]
                                                     if usual and usual != p['name'] else [])
        out.append({'abbr': t.get('abbrev'), 'name': p['name'].split(' ')[-1], 'note': ', '.join(n for n in notes if n)})
    return out or None


def headline(game, a, h, probables):
    """Why tonight's game matters, most interesting first, or None."""
    away, home = game.get('away') or {}, game.get('home') or {}
    nick = lambda t: _nick(t.get('name'))
    if a and h and a['group'] and a['group'] == h['group'] and a.get('div_place', 9) <= 3 and h.get('div_place', 9) <= 3:
        return f"{a['group']} race: {away.get('abbrev')} {a['place'].split(' ')[0]}, {home.get('abbrev')} {h['place'].split(' ')[0]}"
    b2b = [t for t in (away, home) if t.get('rest_days') == 1]
    if len(b2b) == 2:
        return 'Both teams on the second night of a back-to-back'
    if b2b:
        return f"{nick(b2b[0])} on the second night of a back-to-back"
    for t in (away, home):
        p = probables.get(t.get('abbrev'))
        usual = (t.get('goalie') or {}).get('name')
        if p and usual and p['name'] != usual:
            return f"{p['name']} in net for the {nick(t)}, not {usual}"
    for c, t in sorted(((a, away), (h, home)), key=lambda x: -wb._streak_n(x[0])[1] if x[0] else 0):
        if not c:
            continue
        kind, n = wb._streak_n(c)
        if n >= 4:
            return f"{nick(t)} have {'won' if kind == 'W' else 'lost'} {n} straight"
    if a and h and a.get('pts') is not None and h.get('pts') is not None and abs(a['pts'] - h['pts']) >= 16:
        return f"The {a['pts']}-point {nick(away)} visit the {h['pts']}-point {nick(home)}"
    if a and h and a['group'] and a['group'] == h['group']:
        return f"{a['group']} rivals"
    return None


def card(game, ctx, probables, teams=32):
    """Everything the matchup card shows for one NHL game."""
    away, home = game.get('away') or {}, game.get('home') or {}
    a, h = ctx.get(away.get('abbrev')), ctx.get(home.get('abbrev'))
    g = {**game, 'away': {**away, 'abbr': away.get('abbrev')}, 'home': {**home, 'abbr': home.get('abbrev')}}
    c = wb.card(g, ctx, {}, teams=teams)
    o = game.get('odds') or {}
    for t, side in zip(c['teams'], ('away', 'home')):
        imp = o.get(f'{side}_implied')
        t['implied'] = round(imp * 100) if imp is not None else None
        t['playoffs'] = None
        t['badge'] = None
    for r in c['tape']:
        if r['label'] == 'Scoring':
            r['label'] = 'Goals for'
        elif r['label'] == 'Allowed':
            r['label'] = 'Goals against'
        elif r['label'] == 'Road / home':
            pa, ph = _win_pct(a and a.get('away')), _win_pct(h and h.get('home'))
            if pa is not None and ph is not None:
                r.update(wa=round(pa * 100), wb=round(ph * 100), edge=None if pa == ph else 'a' if pa > ph else 'b')
    for r, key in ((r, {'Goals for': 'ppg', 'Goals against': 'papg'}.get(r['label'])) for r in c['tape']):
        if key:
            r['a'], r['b'] = f"{a[key]:.2f}", f"{h[key]:.2f}"
    c['proj_label'], c['proj_suffix'] = 'DK win', '%'
    c['dk'] = line_text(game)
    c['result'] = result_text(game) if game.get('status') == 'Final' else None
    c['goalies'] = goalies(game, probables) if game.get('status') != 'Final' else None
    c['headline'] = headline(game, a, h, probables) if game.get('status') not in ('Live', 'Final') else None
    c['weather'] = None
    return c


def races(rows, games):
    """Each division's top four by points with games played and tonight's
    opponent, divisions with the closest top two first."""
    opp = {}
    for g in games:
        a, h = (g.get('away') or {}).get('abbrev'), (g.get('home') or {}).get('abbrev')
        opp[a], opp[h] = f"at {h}", f"vs {a}"
    divs = {}
    for r in rows:
        if r.get('group'):
            divs.setdefault(r['group'], []).append(r)
    out = []
    for name, rs in divs.items():
        rs.sort(key=lambda r: (-(r.get('pts') or 0), r.get('gp') or 0))
        top = rs[0].get('pts') or 1
        out.append({'name': name, 'gap': (rs[0].get('pts') or 0) - (rs[1].get('pts') or 0) if len(rs) > 1 else 99,
                    'teams': [{'abbr': r['abbr'], 'pts': r.get('pts'), 'gp': r.get('gp'),
                               'width': round((r.get('pts') or 0) / top * 100), 'opp': opp.get(r['abbr'])}
                              for r in rs[:4]]})
    out.sort(key=lambda d: d['gap'])
    return out
