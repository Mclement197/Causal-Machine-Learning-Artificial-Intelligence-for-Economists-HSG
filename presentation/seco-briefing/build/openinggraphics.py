"""Native vector graphics for participation and support. All counts are aggregates."""
def generate(read, out):
    frame = read("extra","descriptive.csv")
    arms = read("q02","partition.csv")
    names = ["No programme","T1  Skills update","T2  Vocational retraining",
             "E1  Work experience","E2  Work with some training"]
    bars = []
    for i, row in frame.iterrows():
        y=174+i*57
        col="Amber" if i==4 else "Forest"
        b=arms.loc[arms.option==row.option].iloc[0]
        bars += [rf"\Word[{col}]{{40}}{{{y}}}{{16}}{{\bfseries {names[i]}}}",
                 rf"\Panel[2]{{275}}{{{y-1}}}{{{b.pct*6:.3f}}}{{19}}{{{col}}}",
                 rf"\RightWord{{641}}{{{y}}}{{17}}{{{row.n:,}}}",
                 rf"\RightWord{{750}}{{{y}}}{{17}}{{{b.pct:.2f}\%}}",
                 rf"\RightWord[{col}]{{907}}{{{y}}}{{18}}{{\bfseries {row.bad_pct:.1f}\%}}"]
        if i<4:
            bars.append(rf"\HRule{{38}}{{{y+37}}}{{882}}")
    (out/"cohort.tex").write_text("\n".join(bars),"utf-8")
    deg=read("q03","degree_cells.csv").set_index("voc_deg")
    arms=["None","T1","T2","E1","E2"]
    mat=[]
    for j,arm in enumerate(arms):
        x=239+j*80
        mat.append(rf"\node[type node,text=Muted,font=\Type{{14}}{{16}}\bfseries] at ({x},172) {{{arm}}};")
        for i,name in enumerate(["No degree","Below university","University"]):
            value=int(deg.loc[i,arm])
            y=214+63*i
            if j==0:
                mat.append(rf"\Word{{33}}{{{y-8}}}{{15}}{{\bfseries {name}}}")
            pct=round(20+78*(value/deg[arms].max().max())**.65)
            fill="Amber!12" if not value else f"Forest!{pct}"
            txt="Amber" if not value else ("white" if pct>=70 else "Ink")
            mat.append(rf"\Panel[3]{{{x-38}}}{{{y-29}}}{{76}}{{58}}{{{fill}}}")
            mat.append(rf"\node[type node,text={txt},font=\Type{{15}}{{16}}\bfseries] at ({x},{y}) {{{value:,}}};")
    grad=read("q04","effects.csv").query("population == 'university' and outcome == 'employment9'").iloc[0]
    assert grad.units=="pp" and grad.n==9694
    mat.append(rf"\Word[Forest]{{33}}{{413}}{{16}}{{\bfseries Graduates · T1 versus none \quad {grad.estimate:+.2f} pp \enspace [{grad.lo:.2f}, {grad.hi:.2f}]}}")
    (out/"degrees.tex").write_text("\n".join(mat),"utf-8")
