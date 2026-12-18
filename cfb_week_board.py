"""
cfb_week_board.py — what each game card on the CFB week page (/cfb) shows.

The NFL week page's card (nfl_week_board.card) with college specifics: the
AP/CFP ranking as the badge, the school's name, the bowl or playoff round
as the headline, no home/road row at a neutral site, and tags the page's
Playoff / Top 25 / conference filters read.
"""
import nfl_week_board as wb

CFP = 'College Football Playoff'
# ESPN's standings use long conference names; the cards use the short ones
# fans use (and cfb_api's own game dicts already carry).
CONF_SHORT = {'Atlantic Coast': 'ACC', 'Southeastern': 'SEC', 'Conference USA': 'C-USA',
              'Mid-American': 'MAC', 'FBS Independents': 'Independent',
              'Sun Belt - East': 'Sun Belt East', 'Sun Belt - West': 'Sun Belt West'}


def team_context(rows):
    """nfl_week_board.team_context over the CFB standings, minus the seed and
    clinch code: ESPN's college 'seed' is a conference-title seed, not a
    playoff one."""
    ctx = wb.team_context([{**r, 'group': CONF_SHORT.get(r.get('group'), r.get('group'))} for r in rows], {})
    for c in ctx.values():
        c['seed'] = c['clincher'] = None
    return ctx


def _ranked(t):
    r = t.get('rank')
    return f"No. {r} " if r and r <= 25 else ''


def round_name(note):
    """ESPN's game note, shortened for a headline: 'College Football Playoff
    First Round Game' -> 'CFP first round', '... Quarterfinal at the Vrbo
    Fiesta Bowl' -> 'CFP quarterfinal, Vrbo Fiesta Bowl'. Bowl names pass
    through."""
    if not note:
        return None
    if not note.startswith(CFP):
        return note
    rest = note[len(CFP):].strip().removesuffix(' Game')
    rnd, _, where = rest.partition(' at the ')
    rnd, where = rnd.split(' Presented by ')[0], where.split(' Presented by ')[0]
    out = 'CFP ' + rnd.lower()
    return f"{out}, {where}" if where else out


def headline(game, a, h):
    """The bowl or playoff round, else a ranked-matchup line, else the NFL
    board's rules (streaks, mismatches, conference rivals)."""
    away, home = game.get('away') or {}, game.get('home') or {}
    name = lambda t: _ranked(t) + (t.get('school') or t.get('abbr') or '')
    matchup = name(away) + (' vs ' if game.get('neutral') else ' at ') + name(home)
    if game.get('note'):
        return f"{round_name(game['note'])}: {matchup}"
    ra, rh = away.get('rank') or 99, home.get('rank') or 99
    if ra <= 25 and rh <= 25:
        return f"{'Top-10' if max(ra, rh) <= 10 else 'Ranked'} matchup: {matchup}"
    if min(ra, rh) <= 25:
        return matchup
    return wb.headline(away, home, a, h)


def card(game, ctx, lines, teams):
    """Everything the matchup card shows for one game (see nfl_week_board.card).
    `teams`: how many teams the scoring/defense ranks run over."""
    a, h = ctx.get((game.get('away') or {}).get('abbr')), ctx.get((game.get('home') or {}).get('abbr'))
    c = wb.card(game, ctx, lines, teams=teams)
    tags = []
    for t, side in zip(c['teams'], ('away', 'home')):
        g = game.get(side) or {}
        r = g.get('rank')
        t['badge'] = f"#{r}" if r and r <= 25 else None
        t['badge_title'] = 'Ranking (CFP late in the season, AP before)'
        t['nick'] = g.get('school') or t['nick']
        t['playoffs'] = None
        if not t['place'] and g.get('conference'):
            t['place'] = g['conference']
        if g.get('conference'):
            tags.append('conf:' + g['conference'])
        if r and r <= 25:
            tags.append('top25')
    if (game.get('note') or '').startswith(CFP):
        tags.append('cfp')
    if game.get('neutral'):
        c['tape'] = [r for r in c['tape'] if r['label'] != 'Road / home']
    c['headline'] = headline(game, a, h) if game.get('status') not in ('Live', 'Final') else None
    c['round'] = round_name(game.get('note'))
    c['tags'] = ' '.join(sorted(set(tags)))
    c['cfp'] = 'cfp' in tags
    return c


def playoff(games, waiting):
    """The playoff strip: every playoff game on this page (time, ranks, line or
    score) plus the teams with byes waiting in later rounds.
    waiting: cfb_api's [{'abbr', 'school', 'rank', 'note'}]."""
    out = []
    for g in games:
        if not (g.get('note') or '').startswith(CFP):
            continue
        mc = g.get('mc') or {}
        out.append({'game_id': g.get('game_id'), 'round': round_name(g['note']), 'status': g.get('status'),
                    'time': g.get('game_time_utc'), 'dk': mc.get('dk'), 'result': mc.get('result'),
                    'teams': [{'abbr': t.get('abbr'), 'school': t.get('school'), 'rank': t.get('rank'),
                               'logo': t.get('logo_url'), 'score': wb._int(t.get('score'))}
                              for t in (g.get('away') or {}, g.get('home') or {})]})
    out.sort(key=lambda x: x['time'] or '')
    byes = [{**w, 'round': round_name(w.get('note'))} for w in waiting]
    return {'games': out, 'byes': sorted(byes, key=lambda w: w.get('rank') or 99)} if out or byes else None
