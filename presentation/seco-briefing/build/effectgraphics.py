"""Write the SECO effect charts as native TikZ, using aggregate exports only."""

ARMS = ("T1", "T2", "E1", "E2")
PROGRAMMES = ("T1  Skills update", "T2  Vocational retraining", "E1  Work experience", "E2  Work with some training")
GROUPS = (
    ("No degree", "No vocational degree"),
    ("Below university", "Vocational degree below university"),
    ("Age 30–39", "Ages 30–39"),
    ("Age 40–50", "Ages 40–50"),
    ("Under 12 months", "Under 12 months unemployed"),
    ("12+ months", "12+ months unemployed"),
)


def scalar(x, places=2, signed=True):
    return format(x, ("+" if signed else "") + f",.{places}f").replace("-", "−")


def interval(row, places=2):
    return f"[{scalar(row.lo, places, False)}, {scalar(row.hi, places, False)}]"


def word(x, y, content, size=15, colour="Ink", *, bold=False, anchor="west"):
    weight = r"\bfseries " if bold else ""
    return (rf"\node[type node,anchor={anchor},text={colour},font=\Type{{{size}}}{{{size}}}{weight}]"
            rf" at ({x:.2f},{y:.2f}) {{{content}}};")


def line(x, y, xx, yy, colour="Edge", width=.7):
    return rf"\draw[{colour},line width={width}bp] ({x:.2f},{y:.2f})--({xx:.2f},{yy:.2f});"


def dot(x, y, colour="Forest", square=False, radius=4):
    if square:
        return rf"\fill[{colour}] ({x-radius:.2f},{y-radius:.2f}) rectangle ({x+radius:.2f},{y+radius:.2f});"
    return rf"\fill[{colour}] ({x:.2f},{y:.2f}) circle ({radius}bp);"


def axis(items, x0, x1, ticks, y0, y1):
    def pos(t):
        return x0 + (t - ticks[0]) * (x1 - x0) / (ticks[-1] - ticks[0])
    for v in ticks:
        k = pos(v)
        items.append(line(k, y0, k, y1, "Slate" if v == 0 else "Edge", 1.2 if v == 0 else .65))
        items.append(word(k, y1 + 14, scalar(v, 0, v != 0), 12, "Muted", anchor="center"))
    return pos


def mark(items, row, pos, y, colour, square=False):
    assert row.lo <= row.estimate <= row.hi
    items.append(line(pos(row.lo), y, pos(row.hi), y, colour, 2.2))
    for bound in [row.lo, row.hi]:
        items.append(line(pos(bound), y-5, pos(bound), y+5, colour, 1.5))
    items.append(dot(pos(row.estimate), y, colour, square))


def headers(items, y, label, title, paired=False):
    items.extend([word(30, y, label, 14, "Forest", bold=True),
                  word(251, y, title, 14, "Forest", bold=True),
                  word(747, y, "Effect", 14, "Forest", bold=True, anchor="east"),
                  word(926, y, r"95\% interval", 14, "Forest", bold=True, anchor="east")])
    if paired:
        items.append(word(170, y, "Method", 14, "Forest", bold=True))


def row_numbers(items, row, y, colour, places=2, size=16):
    items.extend([word(747, y, scalar(row.estimate, places), size, colour, anchor="east", bold=True),
                  word(926, y, interval(row, places), size-1, "Ink", anchor="east")])


def generate(read, out):
    def save(name, items):
        (out / f"effect-{name}.tex").write_text("\n".join(items) + "\n", encoding="utf-8")

    table = read("q04", "effects.csv")
    effects = table[table.population == "common"].set_index(["outcome", "comparison"], verify_integrity=True)
    gates = read("q05", "gates.csv").set_index(["level", "option"], verify_integrity=True)
    forest = read("mcf", "ate.csv").set_index("comparison", verify_integrity=True)
    fgates = read("mcf", "gates.csv").set_index(["level", "option"], verify_integrity=True)
    diffs = [read(source, "differences.csv").set_index(["feature", "option"], verify_integrity=True)
             for source in ("q05", "mcf")]
    passed = [set(t[t.holm <= .05].index) for t in diffs]
    assert len(passed[0]) == 7 and len(passed[1]) == 10 and passed[0] < passed[1]
    assert [sum(k == feature for k, _ in passed[0]) for feature in ("age", "voc_deg", "unem_x0")] == [4, 3, 0]
    emp = effects.loc["employment9"]
    earn = effects.loc["earnings9"]
    assert set(emp.units) == {"pp"} and set(earn.units) == {"local/month"}
    assert set(emp.n) == {46720} and set(forest.n) == {11776}

    # Slide 9. No connecting lines between snapshots.
    items = [word(486, 127, "T2 versus no programme", 19, "Forest", bold=True),
             word(486, 155, "Employment difference in percentage points (pp)", 14, "Muted")]
    pos = axis(items, 586, 903, [-60, -40, -20, 0, 20], 180, 395)
    for j, year in enumerate((3, 6, 9)):
        r = effects.loc[(f"employment{year}", "T2 − None")]
        y = 210 + 74*j
        colour = "Forest" if r.estimate >= 0 else "Amber"
        items.extend([word(486, y, f"Q4 19X{year}", 15, bold=True),
                      line(pos(0), y, pos(r.estimate), y, colour+"!30", 5)])
        mark(items, r, pos, y, colour)
        a = pos(r.estimate) + 22 if r.estimate < 0 else pos(0) - 12
        items.append(word(a, y - 16, scalar(r.estimate), 16, colour, bold=True,
                          anchor="west" if r.estimate < 0 else "east"))
        items.append(word(a, y + 16, interval(r), 13, "Muted",
                          anchor="west" if r.estimate < 0 else "east"))
    save("timing", items)

    # Slides 14 and 15. Supplement the primary AIPW chart with comparison columns.
    sex = read("extra","sex_effects.csv").set_index(["outcome","group","option"],verify_integrity=True)
    items = []
    items.extend([word(30,123,"Versus no programme",14,"Forest",bold=True),
                  word(238,123,"AIPW effect (pp)",14,"Forest",bold=True)])
    for x,label in [(546,"AIPW"),(702,r"95\% interval"),(818,"Boosted only"),(925,"MCF")]:
        items.append(word(x,123,label,14,"Forest",bold=True,anchor="east"))
    items.extend([line(30, 307, 930, 307), word(30, 328, "Direct comparisons", 14, "Forest", bold=True)])
    pos = axis(items, 242, 468, [-30, -20, -10, 0, 10, 20], 145, 421)
    for label, comparison, y in zip((*PROGRAMMES, "T2 minus T1", "E2 minus E1"),
                                    [f"{a} − None" for a in ARMS]+["T2 − T1", "E2 − E1"],
                                    (166, 205, 244, 283, 359, 399), strict=True):
        r = emp.loc[comparison]
        colour = "Forest" if y < 300 else "Amber"
        items.append(word(30, y, label, 15, colour, bold=True))
        mark(items, r, pos, y, colour)
        for x,value in [(546,scalar(r.estimate)),(702,interval(r)),(818,scalar(r.plugin)),
                        (925,scalar(forest.loc[comparison].estimate))]:
            items.append(word(x,y,value,15,colour if x==546 else "Ink",bold=x==546,anchor="east"))
    save("employment", items)

    items = []
    items.extend([word(30,120,"Versus no programme",14,"Forest",bold=True),
                  word(238,120,"AIPW per month",14,"Forest",bold=True)])
    for x,label in [(486,"AIPW"),(628,r"95\% interval"),(738,"Boosted only"),(832,"Men"),(926,"Women")]:
        items.append(word(x,120,label,14,"Forest" if x<800 else "Amber",bold=True,anchor="east"))
    items.append(line(756,108,756,277))
    pos = axis(items, 243, 408, [-1500,0,1500], 140, 276)
    for label, arm, y in zip(PROGRAMMES, ARMS, (156, 190, 224, 258), strict=True):
        r = earn.loc[f"{arm} − None"]
        items.append(word(30, y, label, 15, "Forest", bold=True))
        mark(items, r, pos, y, "Forest")
        for x,value in [(486,scalar(r.estimate,0)),(628,interval(r,0)),(738,scalar(r.plugin,0)),
                        (832,scalar(sex.loc["earnings9","Men",arm].estimate,0)),
                        (926,scalar(sex.loc["earnings9","Women",arm].estimate,0))]:
            items.append(word(x,y,value,15,("Amber" if x>800 else "Forest" if x==486 else "Ink"),
                              bold=x==486,anchor="east"))
    items.append(word(924,292,"The comparison by sex is exploratory.",13,"Amber",anchor="east"))
    r = earn.loc["T2 − T1"]
    items.extend([r"\Panel{30}{313}{900}{44}{Pale}",
                  word(45, 335, "T2 minus T1", 16, "Deep", bold=True),
                  word(230, 335, f"{scalar(r.estimate,0)} {interval(r,0)} per month", 17, "Forest", bold=True),
                  word(905, 335, f"{scalar(emp.loc['T2 − T1'].estimate)} pp in employment", 17,
                       "Amber", anchor="east", bold=True)])
    audit = read("q01", "outcomes.csv")
    quality = audit[audit.year == "19X9"].set_index("option")
    base = quality.loc["None"]
    treated = quality.loc[list(ARMS)]
    assert base.mismatch == base.nonemployed and treated.mismatch.sum() == 0
    items.extend([word(30, 384, "Positive earnings among people recorded as non-employed", 16, "Amber", bold=True),
                  word(30, 413, f"No programme     {int(base.mismatch):,} of {int(base.nonemployed):,} "
                       rf"({int(base.pct_of_nonemployed)}\%)", 15, bold=True),
                  word(475, 413, f"Four programmes combined     0 of {int(treated.nonemployed.sum()):,}", 15, bold=True),
                  word(30, 438, rf"Those {int(base.mismatch):,} people account for {base.pct_of_arm:.2f}\% "
                       rf"of all {int(base.n):,} non-participants in training.", 14, "Muted")])
    save("earnings", items)

    negative = read("q05", "iate.csv").set_index("option").loc["T1", "negative_pct"]
    save("variation", [word(661, 216, rf"{negative:.1f}\%", 47, "Amber", bold=True)])

    # Slide 15. One symmetric diverging scale for all cells.
    items = [word(30, 117, "Group", 15, "Muted", bold=True),
             word(374, 117, "People", 15, "Muted", bold=True, anchor="east")]
    for j, arm in enumerate(ARMS):
        items.append(word(463+132*j, 117, arm, 16, "Deep", bold=True, anchor="center"))
    levels=GROUPS+(("Men","Men · exploratory"),("Women","Women · exploratory"))
    for i, ((level, label), y) in enumerate(zip(levels,(150,184,225,259,300,334,375,409),strict=True)):
        source = gates if i<6 else sex.loc["employment9"]
        n = source.loc[(level, "T1"), "n"]
        items.append(word(30, y, label, 15, "Amber" if i>=6 else "Forest" if i in (2, 3) else "Ink",
                          bold=i in (2,3,6,7)))
        items.append(word(374, y, f"{int(n):,}", 15, "Muted", anchor="east"))
        for j, arm in enumerate(ARMS):
            r = source.loc[(level, arm)]
            assert r.n == n and abs(r.estimate) <= 30
            x = 463 + 132*j
            value = r.estimate
            colour = "Forest" if value >= 0 else "Amber"
            density = round(abs(value)*100/30)
            items.append(rf"\Panel{{{x-64}}}{{{y-15}}}{{128}}{{31}}{{{colour}!{density}}}")
            items.append(word(x, y, scalar(value), 16, "white" if density >= 65 else "Ink",
                              bold=True, anchor="center"))
    items.extend([word(30, 440, "Unemployment uses average months in the ten years before 19X1.", 13, "Muted"),
                  word(553, 440, "−30 pp", 13, "Amber", anchor="east")])
    for j in range(-12, 13):
        c = "Amber" if j < 0 else "Forest"
        items.append(rf"\Panel{{{565+12*(j+12)}}}{{434}}{{12.2}}{{12}}{{{c}!{round(abs(j)*100/12)}}}")
    items.append(word(876, 440, "+30 pp", 13, "Forest"))
    save("groups", items)

    # Slides 16–17. Method pairs share an axis. Use separate direct gap estimates.
    for gap in (False, True):
        items = []
        headers(items, 161, "Comparison" if gap else "Programme", "Employment difference (pp)", paired=True)
        ys = (210, 290, 383) if gap else (204, 266, 328, 390)
        pos = axis(items, 255, 652, [-10, 0, 10, 20, 30] if gap else [-20, -10, 0, 10, 20], 182, 416)
        labels = ("Ages 30–39", "Ages 40–50", "Age gap") if gap else ARMS
        if gap:
            items.append(line(30, 334, 930, 334))
        for i, (label, mid) in enumerate(zip(labels, ys, strict=True)):
            items.append(word(30, mid, label, 16, "Ink", bold=True))
            if gap and i == 2:
                pair = [d.loc[("age", "E1")] for d in diffs]
            elif gap:
                pair = [g.loc[(GROUPS[i+2][0], "E1")] for g in (gates, fgates)]
            else:
                pair = [t.loc[f"{label} − None"] for t in (emp, forest)]
            for k, r in enumerate(pair):
                colour = "Amber" if k else "Forest"
                y = mid + (13 if k else -13)
                items.append(word(170, y, "MCF" if k else "AIPW", 13, colour, bold=True))
                mark(items, r, pos, y, colour, square=bool(k))
                row_numbers(items, r, y, colour, size=15)
        save("age" if gap else "methods", items)
