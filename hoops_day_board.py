"""
hoops_day_board.py — what each game card on the NBA, men's college (CBB)
and women's college (WCBB) basketball day pages shows.

The NFL week page's card (nfl_week_board.card) in basketball terms:
DraftKings' projected score, points for and against per game with league
ranks, the NBA's conference seed or a college team's ranking and
conference record, injuries, and headlines about top seeds, ranked
matchups, back-to-backs and streaks.
"""
import nfl_week_board as wb

# ESPN's standings use long conference names; the cards use the short ones.
CONF_SHORT = {
    'Atlantic Coast': 'ACC', 'Southeastern': 'SEC', 'Atlantic 10': 'A-10', 'Atlantic Sun': 'ASUN',
    'Mid-American': 'MAC', 'Missouri Valley': 'MVC', 'West Coast': 'WCC', 'Conference USA': 'C-USA',
    'Southwestern Athletic': 'SWAC', 'Mid-Eastern Athletic': 'MEAC', 'Coastal Athletic': 'CAA',
    'Metro Atlantic Athletic': 'MAAC', 'Northeast': 'NEC', 'Ohio Valley': 'OVC', 'Southern': 'SoCon',
    'Western Athletic': 'WAC', 'Mountain West': 'MWC', 'Coastal Athletic Association': 'CAA',
    'Horizon League': 'Horizon', 'Ivy League': 'Ivy', 'Patriot League': 'Patriot', 'Summit League': 'Summit',
    'Metro': 'MAAC',
}
_TWO_WORD = ('Trail Blazers',)
_INJ = {'Out': 'out', 'Doubtful': 'doubtful', 'Questionable': 'Q', 'Day-To-Day': 'day-to-day'}


def short_conf(name):
    return CONF_SHORT.get(name, name)


def team_context(rows, sport):
    """nfl_week_board.team_context over the standings. The NBA's place is its
    conference seed ('3rd West'); college rows only lend their group
    (conference) since ESPN's in-conference order isn't trustworthy."""
    ctx = wb.team_context([{**r, 'group': short_conf(r.get('group'))} for r in rows], {})
    for r in rows:
        c = ctx.get(r.get('abbr'))
        if not c:
            continue
        if sport == 'NBA' and r.get('seed'):
            conf = {'Eastern': 'East', 'Western': 'West'}.get(r.get('group'), r.get('group'))
            c['place'], c['conf_seed'] = f"{wb.ordinal(r['seed'])} {conf}", r['seed']
        elif sport != 'NBA':
            c['place'] = None
        c['seed'] = c['clincher'] = None
    return ctx


def _nick(name):
    name = name or ''
    return next((n for n in _TWO_WORD if name.endswith(n)), wb._nick(name))


def injuries(team, limit=3):
    """'Smith out, Jones Q' for the listed players, worst status first."""
    order = list(_INJ)
    xs = [i for i in (team or {}).get('injuries') or [] if i.get('status') in _INJ]
    xs.sort(key=lambda i: order.index(i['status']))
    if not xs:
        return None
    parts = [f"{wb.surname(i.get('name'))} {_INJ[i['status']]}" for i in xs[:limit]]
    return ', '.join(parts) + (f" +{len(xs) - limit}" if len(xs) > limit else '')


def headline(game, a, h, sport):
    """Why the game matters, most interesting first, or None."""
    away, home = game.get('away') or {}, game.get('home') or {}
    if sport == 'NBA':
        nick = lambda t: _nick(t.get('name'))
        sa, sh = (a or {}).get('conf_seed'), (h or {}).get('conf_seed')
        if sa and sh and sa <= 4 and sh <= 4:
            return f"Two top-four seeds: the {a['place']} {nick(away)} at the {h['place']} {nick(home)}"
    else:
        rank = lambda t: t.get('rank') if t.get('rank') and t['rank'] <= 25 else None
        name = lambda t: (f"No. {rank(t)} " if rank(t) else '') + (t.get('school') or t.get('short_name') or t.get('abbr') or '')
        nick = lambda t: t.get('school') or t.get('short_name') or t.get('abbr')
        matchup = name(away) + (' vs ' if game.get('neutral') else ' at ') + name(home)
        ra, rh = rank(away), rank(home)
        if ra and rh:
            return f"{'Top-10' if max(ra, rh) <= 10 else 'Ranked'} matchup: {matchup}"
        if ra or rh:
            return matchup
        if game.get('conference_game') and away.get('conference'):
            return f"{away['conference']} play: {matchup}"
    b2b = [t for t in (away, home) if t.get('rest_days') == 1]
    if sport == 'NBA' and len(b2b) == 2:
        return 'Both teams on the second night of a back-to-back'
    if sport == 'NBA' and b2b:
        return f"{nick(b2b[0])} on the second night of a back-to-back"
    for c, t in sorted(((a, away), (h, home)), key=lambda x: -wb._streak_n(x[0])[1] if x[0] else 0):
        if c:
            kind, n = wb._streak_n(c)
            if n >= 5:
                verb = 'have' if sport == 'NBA' else 'has'            # 'Spurs have', 'Indiana has'
                return f"{nick(t)} {verb} {'won' if kind == 'W' else 'lost'} {n} straight"
    return None


def card(game, ctx, lines, sport, teams):
    """Everything the matchup card shows for one basketball game."""
    away, home = game.get('away') or {}, game.get('home') or {}
    a, h = ctx.get(away.get('abbr')), ctx.get(home.get('abbr'))
    c = wb.card(game, ctx, lines, teams=teams)
    tags = []
    for t, side, cx in zip(c['teams'], ('away', 'home'), (a, h)):
        g = game.get(side) or {}
        t['playoffs'] = None
        t['injuries'] = injuries(g)
        if len(g.get('form') or []) > len(t['form']):
            t['form'] = list(reversed(g['form'][:5]))                    # schedule form is newest first
        t['streak'] = (cx or {}).get('streak')
        if sport == 'NBA':
            t['badge'] = None
            t['nick'] = _nick(g.get('name'))
        else:
            r = g.get('rank')
            t['badge'] = f"#{r}" if r and r <= 25 else None
            t['badge_title'] = 'AP ranking'
            t['nick'] = g.get('school') or g.get('short_name') or t['nick']
            conf = g.get('conference') or (cx or {}).get('group')
            conf = None if conf == 'Other' else conf
            rec = g.get('conf_record') or (f"{g['conf_w']}–{g['conf_l']}" if g.get('conf_w') or g.get('conf_l') else None)
            t['place'] = (f"{conf} {rec.replace('-', '–')}" if rec and rec not in ('0-0', '0–0') else conf) if conf else None
            if conf:
                tags.append('conf:' + conf)
            if r and r <= 25:
                tags.append('top25')
    if game.get('neutral'):
        c['tape'] = [r for r in c['tape'] if r['label'] != 'Road / home']
    for r in c['tape']:
        r['label'] = {'Scoring': 'Points', 'Allowed': 'Allowed'}.get(r['label'], r['label'])
    if not any(t['form'] for t in c['teams']):
        c['form_label'] = 'Streak'
    c['headline'] = headline(game, a, h, sport) if game.get('status') not in ('Live', 'Final') else None
    c['weather'] = None
    c['tags'] = ' '.join(sorted(set(tags)))
    return c


def lines_from_odds(games):
    """{team abbr: {'spread', 'total', 'implied'}} straight from each game's
    scoreboard odds (home_spread / total_line), for a sport with no stored
    predictions to fall back on."""
    out = {}
    for g in games:
        o = g.get('odds') or {}
        spread, total = o.get('home_spread'), o.get('total_line')
        if spread is None or total is None:
            continue
        for side, is_home in (('home', True), ('away', False)):
            abbr = (g.get(side) or {}).get('abbr')
            if abbr:
                out[abbr] = {'spread': spread if is_home else -spread, 'total': total,
                             'implied': total / 2 - spread / 2 if is_home else total / 2 + spread / 2}
    return out


def races(rows, games):
    """NBA: each conference's top six seeds with record and tonight's opponent."""
    opp = {}
    for g in games:
        a, h = (g.get('away') or {}).get('abbr'), (g.get('home') or {}).get('abbr')
        opp[a], opp[h] = f"at {h}", f"vs {a}"
    out = []
    for conf, label in (('Eastern', 'East'), ('Western', 'West')):
        rs = sorted((r for r in rows if r.get('group') == conf and r.get('seed')), key=lambda r: r['seed'])[:6]
        if rs:
            top = max(r.get('pct') or 0 for r in rs) or 1
            out.append({'name': label, 'teams': [{'abbr': r['abbr'], 'seed': r['seed'], 'record': f"{r['w']}–{r['l']}",
                                                  'gb': r.get('gb'), 'width': round((r.get('pct') or 0) / top * 100),
                                                  'opp': opp.get(r['abbr'])} for r in rs]})
    return out
