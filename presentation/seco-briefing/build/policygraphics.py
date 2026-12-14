"""Draw the referral section in TikZ from the bound aggregate tables only."""


def pct(value):
    return f"{value:.2f}\\%"


def ci(row):
    return f"[{row.lo_pp:+.2f}, {row.hi_pp:+.2f}]"


def generate(read, out):
    validation = read("q06", "validation.csv").set_index("rule")
    rules = read("q06", "tree_rules.csv")
    scores = read("q07", "policy_comparison.csv").set_index("split")
    shares = read("q08", "shares.csv").query("split == 'Test'").set_index("option")
    groups = read("q08", "subgroups.csv")
    tree = read("trees", "values.csv").query("split == 'Test'").set_index(["specification", "depth"])
    paired = read("trees", "paired.csv").query("split == 'Test'").set_index(["first", "second", "depth"])
    leaves = read("trees", "rules.csv").query("specification == 'Extended' and depth == 2")
    allocation = read("trees", "by_sex.csv").query(
        "split == 'Test' and specification == 'Exploratory' and depth == 3"
    ).set_index("sex")
    train, test = scores.loc["Training"], scores.loc["Test"]
    assert validation.n.eq(12800).all() and validation.observed_pct.nunique() == 1
    assert test.n == 16000 == tree.n.min() == tree.n.max() and train.n == 64000
    assert test.rule == "Unrestricted" and validation.gain_pp.idxmax() == test.rule
    assert tree.gain_pp.idxmax() == ("Exploratory", 3)
    assert groups.gain_pp.min() > 0 and test.deferred_n == 3
    assert shares.observed_n.sum() == test.n == shares.proposed_n.sum()
    commands = []
    put = commands.append

    def finish(number):
        path = out / f"policy{number}.tex"
        path.write_text("\n".join(commands) + "\n", encoding="utf-8")
        commands.clear()

    def label(x, y, text, size=16, colour="Ink", bold=False, anchor="west"):
        font = "\\bfseries " if bold else ""
        put(rf"\node[type node,anchor={anchor},text={colour},font=\Type{{{size}}}{{{size+2}}}{font}]"
            rf" at ({x},{y}) {{{text}}};")

    def line(a, b, c, d, colour="Edge", weight=0.8):
        put(rf"\draw[{colour},line width={weight}bp] ({a},{b})--({c},{d});")

    def dot(x, y, colour, square=False):
        if square:
            put(rf"\fill[{colour}] ({x-5},{y-5}) rectangle ++(10,10);")
        else:
            put(rf"\fill[{colour}] ({x},{y}) circle[radius=5.7bp];")

    def grid(start, step, end, bottom, tick_y):
        for t in range(0, end + 1, 5):
            x = start + t*step
            line(x, 146, x, bottom, "Edge" if t else "Muted", 0.7 if t else 1.4)
            label(x, tick_y, t, 13, "Muted", anchor="center")

    def estimate(row, y, start, step, colour, square=False):
        low, point, high = [round(start+step*v, 2) for v in (row.lo_pp, row.gain_pp, row.hi_pp)]
        line(low, y, high, y, colour, 2.6)
        for x in (low, high):
            line(x, y-5, x, y+5, colour, 1.4)
        dot(point, y, colour, square)
        label(766, y, f"{row.gain_pp:+.2f}", 18, colour, True, "east")
        label(922, y, ci(row), 16, "Ink", anchor="east")

    def numeric_headers(x):
        label(x, 124, "Employment gain (pp)", 15, "Muted", True)
        label(766, 124, "Gain", 15, "Muted", True, "east")
        label(922, 124, "95\\% interval", 15, "Muted", True, "east")

    # Original selection on validation people. All intervals are pointwise.
    numeric_headers(256)
    label(36, 124, "Original candidate", 15, "Muted", True)
    put(r"\Panel[3]{30}{285}{900}{57}{Pale}")
    grid(256, 16.5, 25, 348, 361)
    for i, rule in enumerate(("Depth 2", "Depth 3", "Unrestricted")):
        y = 181+i*66
        colour = "Forest" if i == 2 else "Slate"
        label(36, y, ("Tree, depth 2", "Tree, depth 3", "Unrestricted")[i], 19, colour, True)
        estimate(validation.loc[rule], y, 256, 16.5, colour)
    counts = rules.groupby(["rule", "programme"]).n_fit.sum()
    assert counts["Depth 2", "T1"] == 51200 and rules.n_fit.eq(rules.n_replayed).all()
    assert counts["Depth 3", "T1"] + counts["Depth 3", "T2"] == 51200
    label(36, 401, r"Tree inputs", 16, "Forest", True)
    label(174, 401, "Vocational qualification, previous unemployment and previous earnings.", 16)
    label(36, 431, "Development", 16, "Forest", True)
    label(174, 431, f"Depth 2 gives everyone T1. Depth 3 gives {counts['Depth 3','T1']:,} people T1 "
          f"and {counts['Depth 3','T2']:,} T2 before checks.", 16)
    finish(20)

    # Gains use the paired quantities before any rounding of employment rates.
    label(46, 144, "Population", 16, "Muted", True)
    for x, caption in ((357, "Observed"), (523, "Proposed"), (684, "Gain (pp)"), (912, r"95\% interval (pp)")):
        label(x, 144, caption, 16, "Muted", True, "east")
    line(30, 166, 930, 166)
    put(r"\Panel[3]{30}{267}{900}{106}{Pale}")
    put(r"\Panel{30}{267}{4}{106}{Forest}")
    for y, row, colour, population in [(208, train, "Slate", "Training"), (314, test, "Forest", "Test")]:
        label(46, y-4, population, 21, colour, True)
        label(46, y+22, f"{int(row.n):,} people", 15, "Muted")
        label(357, y, pct(row.observed_pct), 23, colour, anchor="east")
        label(523, y, pct(row.estimated_pct), 23, colour, True, "east")
        label(684, y, f"{row.gain_pp:+.2f}", 25, colour, True, "east")
        label(912, y, ci(row) if population == "Test" else "Descriptive only", 18, colour, anchor="east")
    label(46, 401, "Training", 16, "Muted", True)
    label(144, 401, "In-sample predictions may overstate the gain because we chose the rule using these data.", 16)
    label(46, 430, "Test", 16, "Forest", True)
    label(144, 430, "We used paired doubly robust estimates and calculated gains before rounding the rates.", 16)
    finish(21)

    # The three pairs use identical test people. A change in depth is descriptive.
    numeric_headers(316)
    label(36, 124, "Permitted inputs", 15, "Muted", True)
    label(245, 124, "Depth", 15, "Muted", True)
    grid(316, 14, 25, 388, 401)
    for i, (name, inputs) in enumerate((("Current", "Original three inputs"),
                                        ("Extended", "Original + age + schooling"),
                                        ("Exploratory", "Original + age + sex"))):
        y = 184 + 82*i
        label(36, y-11, name, 18, "Deep", True)
        label(36, y+13, inputs, 14, "Muted")
        for depth, offset, colour in ((2, -16, "Forest"), (3, 16, "Amber")):
            label(266, y+offset, depth, 16, colour, True, "center")
            estimate(tree.loc[name, depth], y+offset, 316, 14, colour, depth == 3)
        if i < 2:
            line(30, y+41, 930, y+41)
    diff = paired.loc["Extended", "Current", 2]
    inc = tree.loc["Extended", 3].gain_pp - tree.loc["Extended", 2].gain_pp
    label(36, 433, "Extended minus Current at depth 2", 16, "Forest", True)
    label(335, 433, f"{diff.difference_pp:+.2f} pp {ci(diff)}", 16, "Deep", True)
    label(574, 433, f"Extra depth for Extended changes it by {inc:+.2f} pp.", 15, "Muted")
    finish(22)

    # Address each path by its full logical condition, independently of CSV order.
    paths = {"Age ≤ 33 and Schooling ≤ 10": "T2", "Age ≤ 33 and Schooling > 10": "T1",
             "Age > 33 and Schooling ≤ 9": "E1", "Age > 33 and Schooling > 9": "T1"}
    assert len(leaves) == 4 and leaves.n_fit.sum() == 51200
    assert leaves.n_fit.eq(leaves.n_replayed).all()
    assert dict(zip(leaves.conditions, leaves.programme)) == paths
    leaves = leaves.set_index("conditions")
    put(r"\Panel[4]{374}{112}{212}{43}{Deep}")
    label(480, 133, "Age ≤ 33?", 20, "white", True, "center")
    for x, code in ((256, 10), (704, 9)):
        line(480, 155, 480, 166, "Muted", 1.6)
        line(480, 166, x, 166, "Muted", 1.6)
        line(x, 166, x, 206, "Muted", 1.6)
        label(x+10, 185, "Yes" if x == 256 else "No", 14, "Deep", True)
        put(rf"\Panel[4]{{{x-139}}}{{206}}{{278}}{{43}}{{Pale}}")
        label(x, 227, f"Schooling code ≤ {code}?", 18, "Deep", True, "center")
        line(x, 249, x, 262, "Muted", 1.6)
        line(x-112, 262, x+112, 262, "Muted", 1.6)
    for i, path in enumerate(paths):
        x = 144 + i*224
        row = leaves.loc[path]
        colour = "Amber" if i == 2 else "Forest"
        line(x, 262, x, 299, colour, 1.6)
        label(x+10, 280, "Yes" if i % 2 == 0 else "No", 14, colour, True)
        put(rf"\Panel[4]{{{x-95}}}{{299}}{{190}}{{68}}{{{colour}}}")
        label(x, 320, row.programme, 21, "white", True, "center")
        label(x, 347, f"{row.n_fit:,} people", 15, "white", anchor="center")
    example = tree.loc["Extended", 2]
    label(36, 397, "Example", 16, "Amber", True)
    label(150, 397, "A 42-year-old with schooling code 9 reaches E1 if that option has support.", 16)
    label(36, 430, "Test gain", 16, "Forest", True)
    label(150, 430, rf"{example.gain_pp:+.2f} pp  {ci(example)}", 17, "Forest", True)
    label(399, 430, "Exploratory estimate against observed referrals.", 16, "Muted")
    finish(23)

    # Allocation shares, with square and circle markers in addition to colour.
    labels = {"None": "No programme", "T1": "T1", "T2": "T2", "E1": "E1", "E2": "E2"}
    label(36, 124, "Option", 15, "Muted", True)
    label(211, 124, r"Share of the test sample (\%)", 15, "Muted", True)
    for x, name, colour, square in ((703, "Observed", "Amber", True), (828, "Proposed", "Forest", False)):
        dot(x, 124, colour, square)
        label(x+13, 124, name, 15, colour, True)
    for t in range(0, 71, 10):
        x = 211 + t*6.6
        line(x, 146, x, 372, "Muted" if not t else "Edge")
        label(x, 387, t, 13, "Muted", anchor="center")
    for i, (arm, caption) in enumerate(labels.items()):
        y = 168+46*i
        row = shares.loc[arm]
        label(36, y, caption, 17, "Deep", True)
        x1, x2 = [round(211+v*6.6, 2) for v in (row.observed_pct, row.estimated_pct)]
        line(x1, y, x2, y, "Slate", 2.2)
        dot(x1, y, "Amber", True)
        dot(x2, y, "Forest")
        label(782, y, pct(row.observed_pct), 17, "Amber", anchor="east")
        label(909, y, pct(row.estimated_pct), 17, "Forest", True, "east")
    t1 = shares.loc["T1"]
    label(36, 428, pct(test.reassigned_pct), 25, "Forest", True)
    label(145, 428, "would change option.", 17)
    label(383, 428, f"T1 would need {t1.proposed_n:,} places, up from {t1.observed_n:,} in this sample.", 17, "Deep", True)
    finish(24)

    # Keep employment differences and assignment levels in separate panels.
    sex = groups.loc[groups.variable == "Sex"].set_index("level")
    put(r"\Panel[4]{30}{121}{438}{305}{Pale}")
    put(r"\Panel[4]{486}{121}{444}{305}{Wash}")
    label(51, 151, "Unrestricted rule", 21, "Deep", True)
    label(51, 183, "Estimated employment gain (pp)", 16, "Forest", True)
    label(507, 151, "Exploratory tree, depth 3", 21, "Deep", True)
    label(507, 183, r"Proposed referrals within each group (\%)", 16, "Amber", True)
    for i, (group, arm) in enumerate((("Men", "T1"), ("Women", "E1"))):
        y = 237+i*61
        row = sex.loc[group]
        label(51, y, group, 18, "Ink")
        label(252, y, f"{row.gain_pp:+.2f}", 23, "Forest", True, "east")
        label(444, y, ci(row), 17, "Forest", anchor="east")
        label(507, y, group, 18, "Ink")
        label(735, y, pct(allocation.loc[group, arm]), 23, "Amber", True, "east")
        label(762, y, f"to {arm}", 19, "Amber", True)
    for x in (51, 507):
        line(x, 335, x+392, 335)
    label(51, 362, "Every group we checked has a positive estimate.", 15)
    label(51, 389, "Some individuals may still lose out.", 15)
    label(507, 362, "The separate Extended tree omits sex as a split.", 15)
    label(507, 389, "Its underlying predictions still use sex.", 15)
    finish(25)
