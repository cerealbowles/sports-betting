"""
nfl_week_board.py — what each game card on the NFL week page (/nfl) shows.

The schedule used to lead with the model's moneyline and spread picks. They
haven't beaten DraftKings (project_edge_search), so the cards now carry the
Almanac's context instead (standings, form, playoff odds, scoring), with
DraftKings' line as plain information and the picks left to the game
page's Odds & model tab.

Pure functions over data the app already has: the week's game dicts
(nfl_api.build_week_schedule_context), standings rows and ESPN FPI odds
(standings_api), and DraftKings lines per team (app._nfl_game_lines).
"""

SKILL = ('QB', 'RB', 'WR', 'TE')
_INJ_SHORT = {'Out': 'out', 'Doubtful': 'doubtful', 'Questionable': 'Q', 'Injured Reserve': 'IR'}
_INJ_ORDER = {'Out': 0, 'Injured Reserve': 0, 'Doubtful': 1, 'Questionable': 2}
_POS_ORDER = {'QB': 0, 'RB': 1, 'WR': 2, 'TE': 3}
_SUFFIXES = {'Jr.', 'Jr', 'Sr.', 'Sr', 'II', 'III', 'IV', 'V'}


def surname(name):
    """'Marvin Harrison Jr.' -> 'Harrison'."""
    words = [w for w in (name or '').split() if w not in _SUFFIXES]
    return words[-1] if words else (name or '?')


def _int(v):
    """A score as an int ('24' -> 24), or None."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _rank(rows, key, reverse):
    """{abbr: 1-based rank} by key (ties share the better rank)."""
    vals = sorted(((key(r), r['abbr']) for r in rows if key(r) is not None), reverse=reverse)
    out, prev, place = {}, None, 0
    for i, (v, abbr) in enumerate(vals, 1):
        if v != prev:
            place, prev = i, v
        out[abbr] = place
    return out


def _record(w, l, t=None):
    return f"{w}–{l}" + (f"–{t}" if t else '')


def team_context(rows, fpi):
    """{abbr: {...}} for every team: record, division place, seed, clinch
    code, last-5 form (oldest first, for drawing left to right), streak,
    points for/against per game with league ranks, playoff and division
    odds (0-100, from FPI)."""
    rows = [r for r in rows or [] if r.get('abbr')]
    per = lambda r, k: (r[k] / r['gp']) if r.get(k) is not None and r.get('gp') else None
    off = _rank(rows, lambda r: per(r, 'pf'), True)
    dfn = _rank(rows, lambda r: per(r, 'pa'), False)
    out = {}
    for r in rows:
        f = (fpi or {}).get(r['abbr']) or {}
        place = r.get('group_order')
        out[r['abbr']] = {
            'abbr': r['abbr'], 'record': _record(r.get('w') or 0, r.get('l') or 0, r.get('otl')),
            'w': r.get('w') or 0, 'l': r.get('l') or 0,
            'group': r.get('group') or '',
            'place': f"{ordinal(place + 1)} {r['group']}" if place is not None and r.get('group') else None,
            'seed': r['seed'] if r.get('seed') and r['seed'] <= 7 else None,   # ESPN ranks all 16
            'clincher': r.get('clincher'),
            'form': list(reversed((r.get('form') or [])[:5])),
            'streak': r.get('streak'),
            'ppg': per(r, 'pf'), 'ppg_rank': off.get(r['abbr']),
            'papg': per(r, 'pa'), 'papg_rank': dfn.get(r['abbr']),
            'home': r.get('home'), 'away': r.get('away'),
            'playoffs': f.get('playoffs'), 'div': f.get('div'),
        }
    return out


def playoff_text(t):
    """'In', 'Out' or 'Playoffs 46%' for a team's status line."""
    if not t:
        return None
    if t.get('clincher') in ('x', 'y', 'z', '*'):
        return 'In the playoffs'
    if t.get('clincher') == 'e':
        return 'Eliminated'
    p = t.get('playoffs')
    if p is None:
        return None
    return f"Playoffs {'>99' if p > 99 else '<1' if 0 < p < 1 else round(p)}%"


def _streak_n(t):
    s = (t or {}).get('streak') or ''
    return (s[:1], int(s[1:])) if s[1:].isdigit() else (None, 0)


def _nick(name):
    return (name or '').split(' ')[-1]


def headline(away, home, a, h):
    """One line on why this game matters, most interesting fact first, or
    None. away/home: the schedule game's team dicts; a/h: team_context
    entries (may be None)."""
    if not a or not h:
        return None
    an, hn = _nick(away.get('name')), _nick(home.get('name'))
    same_div = a['group'] and a['group'] == h['group']
    open_div = lambda t: t.get('div') is not None and 3 <= t['div'] <= 97
    if same_div and open_div(a) and open_div(h):
        return f"{a['group']} race: {a['abbr']} {round(a['div'])}%, {h['abbr']} {round(h['div'])}% to win it"
    playoff_team = lambda t: t.get('seed') and t['seed'] <= 7
    if playoff_team(a) and playoff_team(h):
        if a['record'] == h['record']:
            return f"Two playoff teams at {a['record']}"
        return f"Two playoff teams: the {a['record']} {an} at the {h['record']} {hn}"
    bubble = [t for t in (a, h) if t.get('playoffs') is not None and 10 <= t['playoffs'] <= 90]
    if bubble:
        t = max(bubble, key=lambda t: min(t['playoffs'], 100 - t['playoffs']))
        nick = an if t is a else hn
        return f"Playoff odds on the line: {nick} at {round(t['playoffs'])}%"
    for t, nick in sorted(((a, an), (h, hn)), key=lambda x: -_streak_n(x[0])[1]):
        kind, n = _streak_n(t)
        if n >= 4:
            return f"{nick} have {'won' if kind == 'W' else 'lost'} {n} straight"
    if abs(a['w'] - h['w']) >= 6:
        return f"The {a['record']} {an} visit the {h['record']} {hn}"
    if same_div:
        return f"{a['group']} rivals"
    return None


def injuries(team, limit=3):
    """'Vidal (RB) out, Harris (WR) Q' for a team's QB/RB/WR/TE on the
    injury report, worst status and most important position first."""
    xs = [i for i in (team or {}).get('injuries') or [] if i.get('pos') in SKILL and i.get('status') in _INJ_ORDER]
    xs.sort(key=lambda i: (_INJ_ORDER[i['status']], _POS_ORDER[i['pos']]))
    if not xs:
        return None
    parts = [f"{surname(i.get('name'))} ({i['pos']}) {_INJ_SHORT[i['status']]}" for i in xs[:limit]]
    more = len(xs) - limit
    return ', '.join(parts) + (f" +{more}" if more > 0 else '')


def weather_text(wx, dome):
    """'38°, gusts 16 mph, 30% rain' or 'Indoors' or None."""
    if dome:
        return 'Indoors'
    if not wx or wx.get('temp') is None:
        return None
    s = f"{round(wx['temp'])}°"
    if (wx.get('gust_mph') or 0) >= 15:
        s += f", gusts {round(wx['gust_mph'])} mph"
    if (wx.get('precip_pct') or 0) >= 30:
        s += f", {round(wx['precip_pct'])}% rain"
    return s


def _fmt_line(v):
    return 'PK' if v == 0 else f"{v:+g}"


def line_text(away, home, lines):
    """(DraftKings line text, {abbr: implied points}) or (None, {}).
    lines: {abbr: {'spread', 'total', 'implied'}} with spread from that
    team's side."""
    la, lh = (lines or {}).get(away.get('abbr')), (lines or {}).get(home.get('abbr'))
    if not la or not lh or la.get('spread') is None:
        return None, {}
    fav, fl = (away, la) if la['spread'] < 0 else (home, lh)
    head = f"{fav['abbr']} {_fmt_line(fl['spread'])}" if fl['spread'] else 'Pick’em'
    text = f"{head} · O/U {lh['total']:g}"
    return text, {away['abbr']: la['implied'], home['abbr']: lh['implied']}


def result_text(away, home, lines):
    """For a final: how it went against DraftKings' line, e.g. 'SF covered
    −8.5 · Under 50.5 by 9.5', or None without a line or score."""
    la, lh = (lines or {}).get(away.get('abbr')), (lines or {}).get(home.get('abbr'))
    sa, sh = _int(away.get('score')), _int(home.get('score'))
    if not la or not lh or sa is None or sh is None or la.get('spread') is None or lh.get('total') is None:
        return None
    margin = sh - sa                                  # home's view
    ats = margin + lh['spread']
    fav, fl = (away, la) if la['spread'] < 0 else (home, lh)
    if lh['spread'] == 0:
        side = 'Pick’em' if not margin else f"{(home if margin > 0 else away)['abbr']} won the pick’em"
    elif ats == 0:
        side = f"Push at {fav['abbr']} {_fmt_line(fl['spread'])}"
    else:
        cover = home if ats > 0 else away
        line = lh['spread'] if cover is home else la['spread']
        side = f"{cover['abbr']} covered {_fmt_line(line)}"
    pts = sh + sa
    tot = lh['total']
    ou = 'Push on the total' if pts == tot else f"{'Over' if pts > tot else 'Under'} {tot:g} by {abs(pts - tot):g}"
    return f"{side} · {ou}"


def _win_pct(rec):
    """'8-0' / '3-2-1' -> win share (ties count half), or None."""
    try:
        n = [int(x) for x in (rec or '').replace('–', '-').split('-')]
    except ValueError:
        return None
    if len(n) < 2 or not sum(n):
        return None
    return (n[0] + (n[2] / 2 if len(n) > 2 else 0)) / sum(n)


def tape_rows(a, h, teams=32):
    """Tale of the tape, away on the left: scoring and points allowed per
    game (bars by league rank, so longer is better on both) and the away
    team's road record against the home team's home record. Each row:
    {'label', 'a', 'b', 'ra', 'rb', 'wa', 'wb', 'edge'}."""
    if not a or not h:
        return []
    rows = []
    for label, key, rk, better in (('Scoring', 'ppg', 'ppg_rank', max), ('Allowed', 'papg', 'papg_rank', min)):
        va, vb = a.get(key), h.get(key)
        if va is None or vb is None or a.get(rk) is None or h.get(rk) is None:
            continue
        width = lambda r: round((teams + 1 - r) / teams * 100)
        rows.append({'label': label, 'a': f"{va:.1f}", 'b': f"{vb:.1f}", 'ra': ordinal(a[rk]), 'rb': ordinal(h[rk]),
                     'wa': width(a[rk]), 'wb': width(h[rk]),
                     'edge': None if va == vb else 'a' if better(va, vb) == va else 'b'})
    pa, pb = _win_pct(a.get('away')), _win_pct(h.get('home'))
    if pa is not None and pb is not None:
        rows.append({'label': 'Road / home', 'a': a['away'].replace('-', '–'), 'b': h['home'].replace('-', '–'),
                     'ra': None, 'rb': None, 'wa': round(pa * 100), 'wb': round(pb * 100),
                     'edge': None if pa == pb else 'a' if pa > pb else 'b'})
    return rows


def card(game, ctx, lines, dome=False, teams=32):
    """Everything the matchup card shows for one game. `teams`: how many
    teams the scoring/defense ranks run over (bar lengths)."""
    away, home = game.get('away') or {}, game.get('home') or {}
    a, h = ctx.get(away.get('abbr')), ctx.get(home.get('abbr'))
    status = game.get('status')
    dk, implied = line_text(away, home, lines)
    rows = []
    for side, t, c in (('away', away, a), ('home', home, h)):
        rows.append({'side': side, 'abbr': t.get('abbr'), 'name': t.get('name'), 'nick': _nick(t.get('name')),
                      'logo': t.get('logo_url'), 'score': _int(t.get('score')), 'implied': implied.get(t.get('abbr')),
                      'record': c['record'] if c else f"{t.get('wins', 0)}–{t.get('losses', 0)}",
                      'place': c['place'] if c else None, 'seed': c['seed'] if c else None,
                      'badge': str(c['seed']) if c and c['seed'] else None,
                      'badge_title': 'Playoff seed if the season ended today',
                      'clincher': c['clincher'] if c else None, 'form': c['form'] if c else [],
                      'playoffs': playoff_text(c), 'injuries': injuries(t)})
    return {
        'headline': headline(away, home, a, h) if status not in ('Live', 'Final') else None,
        'teams': rows, 'tape': tape_rows(a, h, teams), 'dk': dk,
        'result': result_text(away, home, lines) if status == 'Final' else None,
        'weather': weather_text(game.get('weather'), dome) if status not in ('Live', 'Final') else None,
    }


def races(rows, fpi, games):
    """Division races still open (leader under 97% to win it), closest
    first, each with its contenders' odds and this week's opponent.
    games: the week's game dicts, for 'vs BUF Sat'."""
    opp = {}
    for g in games:
        a, h = g.get('away') or {}, g.get('home') or {}
        opp[a.get('abbr')] = f"at {h.get('abbr')}"
        opp[h.get('abbr')] = f"vs {a.get('abbr')}"
    groups = {}
    for r in rows or []:
        f = (fpi or {}).get(r.get('abbr')) or {}
        if r.get('group') and f.get('div') is not None:
            groups.setdefault(r['group'], []).append({'abbr': r['abbr'], 'logo': r.get('logo'), 'div': f['div'],
                                                     'record': _record(r.get('w') or 0, r.get('l') or 0, r.get('otl')),
                                                     'opp': opp.get(r['abbr'])})
    out = []
    for name, ts in groups.items():
        ts.sort(key=lambda t: -t['div'])
        live = [t for t in ts if t['div'] >= 1]
        if ts[0]['div'] < 97 and len(live) >= 2:
            out.append({'name': name, 'teams': live[:3], 'lead': ts[0]['div']})
    out.sort(key=lambda r: r['lead'])
    return out
