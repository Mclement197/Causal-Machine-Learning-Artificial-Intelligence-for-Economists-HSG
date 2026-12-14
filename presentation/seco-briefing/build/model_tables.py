"""Additional aggregate comparisons for the appendix. No estimation."""
from math import log
from effectgraphics import word, line, scalar, interval, ARMS


def generate(read, out):
    data=read("q04","effects.csv").query("population=='common'").set_index(["outcome","comparison"])
    forest=read("mcf","ate.csv").set_index("comparison")
    comparisons=[f"{a} − None" for a in ARMS]+["T2 − T1","E2 − E1"]
    def save(title,items):
        (out/(title+".tex")).write_text("\n".join(items)+"\n","utf-8")
    def cells(items, xs, y, vals, *, header=False, size=15, highlight=()):
        for j,(x,value) in enumerate(zip(xs,vals,strict=True)):
            col="Forest" if header else "Deep" if j in highlight else "Ink"
            items.append(word(x,y,value,size,col,bold=header or j in highlight,anchor="east" if j else "west"))
    def stripe(items,i,y,h):
        if i%2==0:
            items.append(rf"\Panel{{30}}{{{y-h/2}}}{{900}}{{{h}}}{{Wash}}")

    items=[]
    xs=(40,261,415,593,749,916)
    cells(items,xs,125,("Comparison","Boosted only","AIPW",r"95\% interval","MCF",r"95\% interval"),header=True)
    items.append(line(30,144,930,144))
    for i,comparison in enumerate(comparisons):
        y=166+i*37+(9 if i>=4 else 0)
        a=data.loc["employment9",comparison]
        f=forest.loc[comparison]
        stripe(items,i,y,37)
        if i==4:
            items.append(line(30,y-23,930,y-23))
        cells(items,xs,y,(comparison,scalar(a.plugin),scalar(a.estimate),interval(a),
                          scalar(f.estimate),interval(f)),highlight=(0,2,4))
    items.extend([word(39,400,"AIPW takes the boosted forecasts for 46,720 people and corrects for errors using referral probabilities.",15),
                  word(39,429,"The MCF learns from these training cases and averages effects across 11,776 supported test profiles.",15)])
    save("ate-methods",items)

    groups=read("extra","sex_effects.csv").set_index(["outcome","option","group"])
    diffs=read("extra","sex_gaps.csv").set_index(["outcome","option"])
    predictions=read("extra","sex_forest_profiles.csv").set_index(["option","group"])
    for target,k in [("employment9",2),("earnings9",0)]:
        items=[]
        xs=(40,262,465,712,911)
        cells(items,xs,122,("Option","Men","Women","Women minus men","Holm p-value"),header=True)
        items.append(line(30,139,930,139))
        for i,arm in enumerate(ARMS):
            y=159+33*i
            stripe(items,i,y,33)
            men=groups.loc[target,arm,"Men"]
            women=groups.loc[target,arm,"Women"]
            gap=diffs.loc[target,arm]
            values=[arm]+[f"{scalar(row.estimate,k)}  {interval(row,k)}" for row in (men,women,gap)]
            assert gap.log_holm8<log(.001)
            cells(items,xs,y,(*values,r"\(<0.001\)"),size=14,highlight=(0,3))
        items.append(line(30,283,930,283))
        cols=(40,430,585,740,902)
        cells(items,cols,306,("Other estimates for the same options",*ARMS),header=True)
        rows=[("Boosted only · "+sex, [groups.loc[target,a,sex].plugin for a in ARMS])
              for sex in ("Men","Women")]
        if target=="employment9":
            for sex in ("Men","Women"):
                n=int(predictions.loc["T1",sex].n)
                rows.append((f"MCF predictions · {sex} ({n:,})",
                             [predictions.loc[a,sex].mean_iate_pp for a in ARMS]))
        for i,(label,estimates) in enumerate(rows):
            y=337+31*i
            stripe(items,i,y,30)
            cells(items,cols,y,(label,*[scalar(v,k) for v in estimates]),size=14.5)
        if target=="earnings9":
            items.extend([word(40,404,"The forest covered employment only. The lower rows average differences in boosted earnings forecasts by sex.",14,"Muted"),
                          word(40,431,"Every programme comparison uses all recorded monthly amounts in the group, including zeros.",14,"Muted")])
        save("sex-"+target,items)
