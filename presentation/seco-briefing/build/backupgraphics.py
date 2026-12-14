"""Aggregate-only LaTeX tables for the SECO technical appendix.

The caller resolves the run's exports. These routines only format saved estimates,
check their alignment and sum over explicitly listed categories.
"""
from decimal import Decimal, ROUND_HALF_UP

PROGRAMMES = ('T1', 'T2', 'E1', 'E2')
OPTIONS = ('None', *PROGRAMMES)
COMPARISONS = tuple(p + ' − None' for p in PROGRAMMES) + ('T2 − T1', 'E2 − E1')
LEVELS = ('No degree', 'Below university', 'Age 30–39', 'Age 40–50', 'Under 12 months', '12+ months')


def number(x, k=2):
    # Some shares are exactly on a rounding boundary (e.g. 12.975%).
    return f'{Decimal(str(x)).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP):,.{k}f}'


def signed(x, k=2):
    value = number(abs(x), k)
    return ('+' if x > 0 else '−' if x < 0 else '') + value


def pct(x, k=2):
    return number(x, k) + r'\%'


def interval(row, k=2, policy=False):
    low, high = (row.lo_pp, row.hi_pp) if policy else (row.lo, row.hi)
    return f'[{signed(low, k)}, {signed(high, k)}]'


def pvalue(x):
    return r'\(<\)0.001' if x < .001 else number(x, 3)


def word(x, y, s, value, colour='Ink', *, right=False, bold=False):
    command = r'\RightWord' if right else r'\Word'
    weight = r'\bfseries ' if bold else ''
    return f'{command}[{colour}]{{{x}}}{{{y}}}{{{s}}}{{{weight}{value}}}'


def stripe(x, y, w, h, colour='Wash'):
    return rf'\Panel{{{x}}}{{{y}}}{{{w}}}{{{h}}}{{{colour}}}'


def rule(x, y, w):
    return rf'\HRule{{{x}}}{{{y}}}{{{w}}}'


def table(headings, rows, x, y, step=34, size=15, *, width=900, start=30,
          left=(0,), accent=(), breaks=()):
    """Draw directly at slide coordinates. Every column has a fixed anchor."""
    data = []
    for index, row in enumerate([headings, *rows]):
        if len(row) != len(x):
            raise ValueError('Check appendix table columns')
        base = y + index * step
        if index % 2 == 1:
            data.append(stripe(start, base - (step - size) / 2, width, step))
        if index == 1 or index - 1 in breaks:
            data.append(rule(start, base - (step - size) / 2, width))
        for col, value in enumerate(row):
            if value == '':
                continue
            mark = index > 0 and col in accent
            colour = 'Forest' if index == 0 else 'Amber' if mark else 'Ink'
            data.append(word(x[col], base, size if index else min(14, size), value,
                             colour, right=col not in left, bold=not index or mark))
    return data


def snapshots(df, family):
    rows = []
    for comparison in COMPARISONS:
        row = [comparison]
        for year in (3, 6, 9):
            r = df.loc[(f'{family}{year}', comparison)]
            digits = 2 if family == 'employment' else 0
            row.extend([signed(r.estimate, digits), interval(r, digits)])
        rows.append(row)
    return table(['Contrast', '19X3', r'95\% interval', '19X6', r'95\% interval', '19X9', r'95\% interval'],
                 rows, [41, 217, 383, 480, 646, 743, 918], 129, 48, 15,
                 accent=(5,), breaks=(4,))


def group_effects(gates):
    data = []
    for j, option in enumerate(PROGRAMMES):
        data.append(word(366 + 182*j, 115, 16, option, 'Forest', right=True, bold=True))
    data.append(word(42, 115, 15, 'Group', 'Forest', bold=True))
    data.append(word(222, 115, 15, 'People', 'Forest', right=True, bold=True))
    for i, level in enumerate(LEVELS):
        y = 143 + 52*i
        if i % 2 == 0:
            data.extend([stripe(30, y-5, 900, 52), rule(30, y-5, 900)])
        data.append(word(42, y+12, 14, level))
        data.append(word(222, y+12, 14, number(gates.loc[(level, 'T1')].n, 0), right=True))
        for j, option in enumerate(PROGRAMMES):
            x = 366 + 182*j
            g = gates.loc[(level, option)]
            data.extend([word(x, y, 16, signed(g.estimate), 'Forest', right=True, bold=True),
                         word(x, y+22, 14, interval(g), 'Muted', right=True)])
    return data


def group_tests(primary, forest):
    data = []
    headings = [(41, 'Difference'), (237, 'Option'), (375, 'AIPW'), (530, r'95\% interval'),
                (594, 'Holm p'), (679, 'MCF'), (846, r'95\% interval'), (920, 'Holm p')]
    for j, (x, label) in enumerate(headings):
        data.append(word(x, 109, 14, label, 'Forest', right=j > 1, bold=True))
    for i, (key, desc) in enumerate([
        ('voc_deg', ['Below university', 'minus no degree']),
        ('age', ['Age 40–50', 'minus age 30–39']),
        ('unem_x0', ['12+ months', 'minus under 12 months'])
    ]):
        top = 134 + i*107
        if i != 1:
            data.append(stripe(30, top-6, 900, 107))
        data.append(rule(30, top-6, 900))
        for k, line in enumerate(desc):
            data.append(word(41, top+27+22*k, 15, line, 'Ink', bold=not k))
        for j, option in enumerate(PROGRAMMES):
            y = top + j*26
            a, b = [d.loc[(key, option)] for d in (primary, forest)]
            if a.contrast != b.contrast:
                raise ValueError('Subgroup contrast orientations disagree')
            data.append(word(237, y, 14, option, 'Ink', bold=True))
            for v, x, u, p in ((a, 375, 530, 594), (b, 679, 846, 920)):
                extra = v is b and a.holm >= .05 and b.holm < .05
                colour = 'Amber' if extra else 'Forest' if v.holm < .05 else 'Muted'
                data.extend([word(x, y, 14, signed(v.estimate), right=True),
                             word(u, y, 14, interval(v), right=True),
                             word(p, y, 14, pvalue(v.holm), colour, right=True, bold=v.holm < .05)])
    return data


def profile_ranges(read):
    data = []
    for x, title, align in [(40, 'Model', False), (171, 'Option', False), (248, 'P10 to P90 with median', False),
                            (603, 'P10', True), (702, 'Median', True), (797, 'P90', True), (920, 'Negative', True)]:
        data.append(word(x, 113, 14, title, 'Forest', right=align, bold=True))
    def scale(z):
        return 412 + 3*z
    data.extend([stripe(30, 147, 900, 148), rule(30, 147, 900), rule(30, 295, 900),
                 rf'\draw[Slate,line width=.8bp] ({scale(0)},144)--({scale(0)},441);'])
    for z in (-50, 0, 40):
        data.append(word(scale(z)+4, 133, 11, signed(z, 0), 'Muted', right=True))
    for k, (group, model, pop) in enumerate([('q05', 'Boosting', '46,720 training'),
                                             ('mcf', 'MCF', '11,776 test')]):
        stats = read(group, 'iate.csv').set_index('option')
        y0 = 158 + 148*k
        data.extend([word(40, y0+41, 16, model, 'Ink', bold=True),
                     word(40, y0+65, 14, pop, 'Muted')])
        for j, option in enumerate(PROGRAMMES):
            row = stats.loc[option]
            y = y0 + 37*j
            data.append(word(171, y, 16, option, bold=True))
            data.append(rf'\draw[Forest,line width=3bp] ({scale(row.p10)},{y+6})--({scale(row.p90)},{y+6});')
            data.append(rf'\fill[Amber] ({scale(row["median"])},{y+6}) circle[radius=5bp];')
            for x, v in [(603, signed(row.p10)), (702, signed(row['median'])),
                         (797, signed(row.p90)), (920, pct(row.negative_pct, 1))]:
                data.append(word(x, y, 15, v, 'Amber' if x == 702 else 'Ink', right=True))
    return data


def tree_tables(rules, paired, name, against):
    # Translate each successive condition without collapsing paths that give the same action.
    # A "not below university" split includes university graduates AND people with no degree.
    labels = {'Degree is below university': 'Vocational, below university',
              'Degree is not below university': 'No degree or university degree',
              'Degree is university': 'University degree',
              'Degree is not university': 'No university degree',
              'Sex is female': 'Woman', 'Sex is male': 'Man'}
    def short(s):
        text = labels.get(s, s).replace('Prior monthly earnings', 'Earnings')
        return (text.replace('Unemployment months', 'Months unemployed')
                .replace('Schooling', 'Schooling code').replace('≤', r'\(\leq\)').replace('>', r'\(>\)'))
    part = rules[rules.specification == name]
    rows, lines = [], []
    for depth in (2, 3):
        sub = part[part.depth == depth]
        if sub.n_fit.sum() != 51_200 or (sub.n_fit != sub.n_replayed).any():
            raise ValueError(f'Leaf counts failed for {name}, depth {depth}')
        for j, r in enumerate(sub.itertuples()):
            tests = [short(t) for t in r.conditions.split(' and ')]
            rows.append([str(depth) if not j else '', *tests, *['']*(3-len(tests)),
                         r.programme, number(r.n_fit, 0)])
        q = paired.loc[('Test', depth, *against)]
        lines.append(f'Depth {depth} \u2002 {signed(q.difference_pp)} {interval(q, policy=True)}')
    step = {5: 43, 7: 32, 11: 22}[len(rows)]
    data = table(['Depth', 'First condition', 'Second', 'Third', 'Option', 'People'], rows,
                 [39, 110, 365, 565, 784, 918], 114, step, 14,
                 left=(0, 1, 2, 3, 4), accent=(4,), breaks=(len(part[part.depth == 2]),))
    data.extend([rule(30, 375, 900),
                 word(40, 386, 14, f'{against[0]} minus {against[1]}', 'Forest', bold=True),
                 word(350, 386, 14, lines[0].replace('\u2002', r'\enspace')),
                 word(650, 386, 14, lines[1].replace('\u2002', r'\enspace')),
                 word(40, 419, 14, r'Paired test gains in Q4 19X9 employment, pp with pointwise 95\% intervals. These comparisons are exploratory.', 'Muted')])
    return data


def generate(read, out):
    def write(i, items):
        (out / f'backup{i:02d}.tex').write_text('\n'.join(items) + '\n', encoding='utf-8')

    full = read('extra', 'descriptive.csv').set_index('option').loc[list(OPTIONS)]
    audit = read('q01', 'outcomes.csv')
    audit = audit[audit.year == '19X9'].set_index('option').loc[list(OPTIONS)]
    assert full.n.sum() == 80_000 and audit.n.sum() == 64_000
    base = [[option, number(r.n, 0), number(r.age, 1), pct(r.women_pct, 1),
             pct(r.no_degree_pct, 1), number(r.prior_earnings, 0), pct(r.bad_pct, 1)]
            for option, r in full.iterrows()]
    check = [[option, number(r.n, 0), number(r.nonemployed, 0), number(r.mismatch, 0),
              pct(r.pct_of_nonemployed, 1), pct(r.pct_of_arm)] for option, r in audit.iterrows()]
    write(1, table(['Option', 'People', 'Mean age', 'Women', 'No vocational degree',
                    'Mean prior earnings', 'Very bad prospects'],
                   base, [41, 175, 280, 381, 563, 735, 918], 111, 24, 14, accent=(6,))
          + table(['Option', 'People', 'Out of work', 'Positive earnings if out of work',
                   'Of those out of work', 'Of group'], check,
                  [41, 175, 306, 584, 774, 918], 310, 24, 14, accent=(3,)))

    effects = read('q04', 'effects.csv')
    effects = effects[effects.population == 'common'].set_index(['outcome', 'comparison'])
    emp = effects.loc['employment9'].loc[list(COMPARISONS[:4])]
    balance = read('q03', 'balance.csv').pivot(index='option', columns='method', values='max_abs_smd')
    profiles = read('q03', 'profiles.csv')
    assert profiles.n.sum() == 64_000 and set(profiles.n) == {46_720, 9_694, 7_586}
    assert (emp.n == 46_720).all() and (emp.strict_n == 37_125).all()
    balances = [[option, number(balance.at[option, 'raw'], 3), number(balance.at[option, 'weighted'], 3)]
                for option in OPTIONS]
    screens = [[c, signed(r.estimate), signed(r.strict_estimate), signed(r.strict_estimate-r.estimate)]
               for c, r in emp.iterrows()]
    write(2, table(['Option', 'Unweighted', 'Weighted'], balances, [41, 260, 412], 233, 36, 15,
                   width=395, accent=(2,))
          + table(['Contrast', r'1\%', r'2.5\%', 'Change'], screens, [481, 690, 805, 921],
                  233, 36, 15, width=460, start=470, accent=(3,))
          + [word(481, 413, 14, r'The 2.5\% screen retains 37,125 people.', 'Muted')])
    write(3, snapshots(effects, 'employment'))
    write(4, snapshots(effects, 'earnings'))
    write(5, table(['Contrast', 'Boosted only', 'AIPW'], [[c, signed(r.plugin), signed(r.estimate)]
                  for c, r in emp.iterrows()], [581, 799, 916], 187, 43, 16,
                  width=360, start=570, accent=(2,)))
    write(6, group_effects(read('q05', 'gates.csv').set_index(['level', 'option'])))
    write(7, group_tests(*(read(src, 'differences.csv').set_index(['feature', 'option'])
                           for src in ('q05', 'mcf'))))
    write(8, profile_ranges(read))
    tree_rules = read('trees', 'rules.csv')
    paired = read('trees', 'paired.csv').set_index(['split', 'depth', 'first', 'second'])
    for i, (name, contrast) in enumerate([('Current', ('Extended', 'Current')),
                                          ('Extended', ('Exploratory', 'Extended')),
                                          ('Exploratory', ('Exploratory', 'Current'))], 9):
        write(i, tree_tables(tree_rules, paired, name, contrast))

    weights = read('q07', 'weight_sensitivity.csv')
    write(12, table(['Floor', 'Clipped', 'Gain', r'95\% interval'],
                    [[pct(r.propensity_floor*100, 1), number(r.clipped_matches, 0),
                      signed(r.gain_pp), interval(r, policy=True)] for r in weights.itertuples()],
                    [472, 627, 732, 916], 211, 45, 16, width=470, start=460, accent=(2,)))

    groups = read('q08', 'subgroups.csv').set_index('level')
    order = ['No degree', 'Below university', 'University', *LEVELS[2:], 'Men', 'Women']
    rows = []
    for label in order:
        r = groups.loc[label]
        rows.append([r.variable, label, number(r.n, 0), pct(r.observed_pct), pct(r.estimated_pct),
                     signed(r.gain_pp), interval(r, policy=True)])
    write(13, table(['Group', 'Category', 'People', 'Observed', 'Estimated', 'Gain', r'95\% interval'],
                    rows, [41, 198, 415, 515, 634, 740, 918], 117, 34, 15,
                    left=(0, 1), accent=(5,), breaks=(3, 5, 7)))

    shares = read('q08', 'shares.csv').set_index(['split', 'option']).loc['Test']
    add = read('trees', 'shares.csv').set_index(['split', 'specification', 'depth', 'option']).sort_index()
    tree = add.loc[('Test', 'Extended', 2)]
    values = read('trees', 'values.csv').set_index(['split', 'specification', 'depth'])
    val = values.loc[('Test', 'Extended', 2)]
    primary = read('q07', 'policy_comparison.csv').set_index('split').loc['Test']
    assert val.n == primary.n == 16_000
    rows = []
    for option in OPTIONS:
        s, t = shares.loc[option], tree.loc[option]
        assert abs(s.observed_pct-t.observed_pct) < 1.e-8
        count = round(t.proposed_pct * val.n / 100)
        assert abs(count - t.proposed_pct * val.n / 100) < 1.e-8
        rows.append([option, number(s.observed_n, 0), pct(s.observed_pct), number(s.proposed_n, 0),
                     pct(s.estimated_pct), number(count, 0), pct(t.proposed_pct)])
    write(14, table(['Option', 'People', 'Share', 'People', 'Share', 'People', 'Share'],
                    rows, [41, 227, 350, 500, 628, 783, 915], 162, 38, 16, accent=(6,))
          + [word(41, 405, 15, 'Deferrals', 'Forest', bold=True),
             word(500, 405, 16, number(primary.deferred_n, 0), right=True, bold=True),
             word(783, 405, 16, number(val.deferred_n, 0), right=True, bold=True)])
