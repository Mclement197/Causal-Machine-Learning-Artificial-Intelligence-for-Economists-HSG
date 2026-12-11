function renderLecture4(data) {
  const panel = document.getElementById("panel-lecture4");
  const num = (x, d = 0) => Number(x).toLocaleString("en-US", {maximumFractionDigits: d, minimumFractionDigits: d});
  const esc = x => String(x).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const outcomes = {
    earnings: {name: "Earnings", units: "local currency units per month", short: "per month", multiplier: 1, digits: 1},
    employment: {name: "Employment", units: "percentage points", short: "pp", multiplier: 100, digits: 2}
  };
  const features = {sex: "Sex", voc_deg: "Vocational education", age: "Age", nation: "Nationality"};
  function describeGroup(row) {
    if (row.feature==="age") return "people aged "+esc(row.label);
    if (row.feature==="sex") return esc(row.label.toLowerCase());
    if (row.feature==="voc_deg") return ["people with no vocational degree","people with a vocational degree below university level","university graduates"][row.level];
    return 'the “'+esc(row.label)+'” nationality group';
  }
  const featureNotes = {
    prior_earnings: ["Prior earnings", "per month", 0],
    prior_employment_months: ["Prior employment", "months", 1],
    schooling: ["Schooling", "years", 1],
    caseworker_prospects: ["Caseworker prospects score", "1–4 scale", 2],
    regional_unemployment: ["Regional unemployment", "%", 2]
  };
  const teal = "#147368", mauve = "#735d87", muted = "#54686a", grid = "#d5e0da";
  const toUnits = (v, y) => v * outcomes[y].multiplier;
  const effect = (v, y, signed = false) => (signed && v > 0 ? "+" : "") + num(toUnits(v, y), outcomes[y].digits);
  const amount = (v, y, signed = false) => `${effect(v, y, signed)} ${outcomes[y].short}`;
  const ci = (r, y, key = "") => `[${effect(r[key + "lo"], y)}, ${effect(r[key + "hi"], y)}]`;
  const probability = p => !Number.isFinite(p) ? "n/a" : p < .001 ? "&lt;0.001" : num(p,3);
  const get = id => panel.querySelector("#l4-" + id);
  const style = `<style>
    #panel-lecture4 .l4-stack{display:grid;gap:1rem}
    #panel-lecture4 .l4-facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr));gap:.8rem;margin:1rem 0}
    #panel-lecture4 .l4-fact{border-left:3px solid ${teal};padding:.3rem .85rem}
    #panel-lecture4 .l4-fact strong{display:block;font-size:1.38rem;font-variant-numeric:tabular-nums;margin:.17rem 0}
    #panel-lecture4 .l4-cap{font-size:.8rem;color:${muted};font-weight:600}
    #panel-lecture4 .l4-chart{width:100%;height:auto;display:block;margin:.7rem 0 .2rem;overflow:visible}
    #panel-lecture4 .l4-svg-box{width:100%;margin:0}
    #panel-lecture4 .l4-svg-box figcaption{font-size:.83rem;color:${muted}}
    #panel-lecture4 .l4-scroll{overflow-x:auto}
    #panel-lecture4 .l4-details{margin-top:1rem}
    #panel-lecture4 .l4-details>summary{cursor:pointer;font-size:.9rem;font-weight:650;color:${teal}}
    #panel-lecture4 .l4-detail-line{border-top:1px solid ${grid};padding-top:.8rem;margin:.9rem 0 0}
    #panel-lecture4 .l4-tagline{max-width:75ch}
    #panel-lecture4 .l4-controls{display:flex;gap:1rem;flex-wrap:wrap;align-items:end;margin:.9rem 0 1rem}
    #panel-lecture4 .l4-controls label{display:grid;gap:.25rem;font-size:.78rem;font-weight:650}
    #panel-lecture4 .l4-controls select{font:inherit;font-size:.9rem;background:#fff;color:#1c3737;border:1px solid #a7bdb5;border-radius:6px;padding:.42rem .7rem;min-height:36px}
    #panel-lecture4 .l4-prompt{font-size:1.04rem;line-height:1.55}
    #panel-lecture4 .l4-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,21rem),1fr));gap:1rem}
    #panel-lecture4 .l4-grid>*{min-width:0}
    #panel-lecture4 .l4-grid h4{margin:.1rem 0}
    #panel-lecture4 .l4-density .l4-svg-box{border-top:1px solid ${grid};padding-top:.7rem}
    #panel-lecture4 .l4-inline{white-space:nowrap}
    #panel-lecture4 .table-wrap{overflow-x:auto}
    #panel-lecture4 table{white-space:nowrap}
    #panel-lecture4 .l4-compact{width:100%;max-width:57rem}
    #panel-lecture4 .l4-axis{fill:${muted};font-size:12px}
    #panel-lecture4 .l4-label{fill:#293d3c;font-size:12px}
    @media (max-width:540px){#panel-lecture4 .l4-axis,#panel-lecture4 .l4-label{font-size:14px}#panel-lecture4 .l4-controls{gap:.65rem}}
  </style>`;
  const sel = (id, label, items) => `<label for="l4-${id}">${label}<select id="l4-${id}">${Object.entries(items).map(([v,t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("")}</select></label>`;
  const outcomeSel = id => sel(id, "Outcome", Object.fromEntries(Object.entries(outcomes).map(([k,v]) => [k,v.name])));
  const fact = (label, value, detail) => `<div class="l4-fact"><span class="l4-cap">${label}</span><strong>${value}</strong><span class="detail">${detail}</span></div>`;
  const table = (headers, rows) => `<div class="table-wrap"><table><thead><tr>${headers.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(row => `<tr>${row.map((v,i) => i ? `<td>${v}</td>` : `<th scope="row">${v}</th>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  const expand = (label, body) => `<details class="l4-details"><summary>${label}</summary>${body}</details>`;
  const sectionHead = (over, title, desc) => `<div class="section-head"><div><p class="eyebrow">${over}</p><h2>${title}</h2><p class="l4-tagline">${desc}</p></div></div>`;
  const draw = (w,h,desc,body) => `<svg class="l4-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(desc)}" xmlns="http://www.w3.org/2000/svg"><title>${esc(desc)}</title>${body}</svg>`;
  const line = (x1,y1,x2,y2,color,extra = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" ${extra}/>`;
  const label = (x,y,v,anchor = "middle",cls = "l4-axis") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${esc(v)}</text>`;
  function axis(lo,hi,count = 5) {
    if (hi <= lo) {hi += .5; lo -= .5;}
    const rough = (hi-lo) / count, base = 10 ** Math.floor(Math.log10(rough));
    const step = [1,2,2.5,5,10].map(v=>v*base).find(v=>v>=rough);
    const lower = Math.floor(lo/step)*step, upper = Math.ceil(hi/step)*step;
    const ticks = Array.from({length: Math.round((upper-lower)/step)+1}, (_,i)=>lower+i*step);
    return {lo:lower, hi:upper, ticks, digits: Math.max(0,-Math.floor(Math.log10(step))) + (step/base===2.5 ? 1 : 0)};
  }
  const between = (value, a, left, right) => left + (value-a.lo)*(right-left)/(a.hi-a.lo);
  function intervalPlot(rows, y, ref, refLabel) {
    const w=window.matchMedia("(max-width: 540px)").matches ? 445 : 650;
    const left=Math.min(188,Math.max(118,...rows.map(r=>r.name.length*6.7+12))), right=w-32;
    const top=23, rowH=28, bottom=top + rowH*rows.length, height=bottom+46;
    const vals=rows.flatMap(r=>[toUnits(r.lo,y),toUnits(r.hi,y)]);
    if (ref !== null) vals.push(toUnits(ref,y));
    const a=axis(Math.min(...vals),Math.max(...vals)), x=v=>between(v,a,left,right);
    let s=a.ticks.map(v=>line(x(v),top-14,x(v),bottom,grid)+label(x(v),bottom+17,num(v,a.digits))).join("");
    if(ref !== null) {const xx=x(toUnits(ref,y));s+=line(xx,top-14,xx,bottom,mauve,'stroke-width="1.5" stroke-dasharray="4 4"');}
    rows.forEach((r,i)=>{
      const yy=top+i*rowH, col=r.color||teal, low=x(toUnits(r.lo,y)), high=x(toUnits(r.hi,y));
      s+=label(left-10,yy+4,r.name,"end","l4-label")+line(low,yy,high,yy,col,'stroke-width="2.2"')+line(low,yy-3,low,yy+3,col)+line(high,yy-3,high,yy+3,col);
      s+=`<circle cx="${x(toUnits(r.estimate,y))}" cy="${yy}" r="4.6" fill="${col}"><title>${esc(r.name)}: ${amount(r.estimate,y)}, 95% CI ${ci(r,y)}</title></circle>`;
    });
    s+=label((left+right)/2,bottom+38,outcomes[y].units);
    const caption=`Dots show estimates. Bars show pointwise 95% confidence intervals${refLabel ? ". The dashed line marks "+refLabel : ""}. The horizontal scale follows the estimates.`;
    return `<figure class="l4-svg-box l4-compact">${draw(w,height,outcomes[y].name + " treatment effects and confidence intervals",s)}<figcaption>${caption}</figcaption></figure>`;
  }
  function agePlot(rows,y,ref,refLabel) {
    const w=window.matchMedia("(max-width: 540px)").matches?445:650, h=234, left=54, right=w-19, top=29, bottom=h-45;
    const ordered=rows.slice().sort((a,b)=>a.level-b.level);
    const ages=ordered.map(r=>r.level), ax={lo:ages[0],hi:ages[ages.length-1]};
    const bounds=ordered.flatMap(r=>[toUnits(r.lo,y),toUnits(r.hi,y)]).concat(toUnits(ref,y));
    const ay=axis(Math.min(...bounds),Math.max(...bounds),5);
    const px=v=>between(v,ax,left,right), py=v=>between(toUnits(v,y),ay,bottom,top);
    let content=ay.ticks.map(t=>{const v=between(t,ay,bottom,top);return line(left,v,right,v,grid)+label(left-6,v+4,num(t,ay.digits),"end");}).join("");
    content+=ages.filter((a,i)=>i===0||i===ages.length-1||a%5===0).map(a=>label(px(a),bottom+19,a)).join("");
    const coords=(items,k)=>items.map(r=>px(r.level)+","+py(r[k])).join(" ");
    content+=`<polygon points="${coords(ordered,"hi")} ${coords(ordered.slice().reverse(),"lo")}" fill="#bbd9d0"/>`;
    content+=line(left,py(ref),right,py(ref),mauve,'stroke-width="1.7" stroke-dasharray="5 4"');
    content+=`<polyline points="${coords(ordered,"estimate")}" fill="none" stroke="${teal}" stroke-width="2"/>`;
    for(const r of ordered)content+=`<circle cx="${px(r.level)}" cy="${py(r.estimate)}" r="3.1" fill="${teal}"><title>Age ${r.level}: ${amount(r.estimate,y)}, 95% CI ${ci(r,y)}</title></circle>`;
    content+=label(left,14,outcomes[y].units,"start")+label((left+right)/2,h-4,"Age at baseline (years)");
    return `<figure class="l4-svg-box l4-compact">${draw(w,h,"Effect by age with pointwise confidence intervals",content)}<figcaption>Each dot represents one age. Shading shows pointwise 95% confidence intervals. The dashed line marks ${refLabel}.</figcaption></figure>`;
  }
  function iatePlots(dist, y) {
    const nativeSorted=Array.isArray(dist.mcf_sorted), qs=nativeSorted?dist.mcf_sorted:dist.quantiles;
    const density=dist.mcf_density || [], bins=dist.histogram, w=436, h=208, left=55, right=w-17, top=13, bottom=h-49;
    const percentile=q=>Number(q.p);
    const ay=axis(Math.min(...qs.map(q=>toUnits(q.value,y))),Math.max(...qs.map(q=>toUnits(q.value,y))),4);
    const yp=v=>between(v,ay,bottom,top), xp=p=>left+(right-left)*p;
    let qplot=ay.ticks.map(v=>line(left,yp(v),right,yp(v),v===0?muted:grid)+label(left-6,yp(v)+4,num(v,ay.digits),"end")).join("");
    qplot += [0,.25,.5,.75,1].map(p=>label(xp(p),bottom+19,num(p*100))).join("");
    const overall=toUnits(data.ate.find(r=>r.outcome===y).estimate,y);
    qplot+=line(left,yp(overall),right,yp(overall),mauve,'stroke-width="1.5" stroke-dasharray="4 4"');
    const coords=qs.map(q=>[xp(percentile(q)),yp(toUnits(q.value,y))].join(",")).join(" ");
    qplot+=`<polyline points="${coords}" fill="none" stroke="${teal}" stroke-width="3" stroke-linejoin="round"/>`+label((left+right)/2,h-7,"Percentile of estimated effect");
    const countTotal = bins.reduce((a,b)=>a+b.count,0);
    const shares=bins.map(b=>100*b.count/countTotal);
    // An equal-width bin has mass approximately density times its width in the original units.
    const widthRaw=bins[0].hi-bins[0].lo, smooth=density.map(point=>100*point.density*widthRaw);
    const xRange=[bins[0].lo,bins[bins.length-1].hi,...density.map(point=>point.x)].map(v=>toUnits(v,y));
    const ax=axis(Math.min(...xRange),Math.max(...xRange),4), by=axis(0,Math.max(...shares,...smooth),4);
    const xx=v=>between(v,ax,left,right), yy=v=>between(v,by,bottom,top);
    let hist=by.ticks.map(v=>line(left,yy(v),right,yy(v),grid)+label(left-6,yy(v)+4,num(v,by.digits)+"%","end")).join("");
    bins.forEach((b,i)=>{
      const x1=xx(toUnits(b.lo,y)), x2=xx(toUnits(b.hi,y)), y1=yy(shares[i]);
      hist+=`<rect x="${x1+.3}" y="${y1}" width="${Math.max(.1,x2-x1-.6)}" height="${bottom-y1}" fill="#82b7a9"><title>${effect(b.lo,y)} to ${amount(b.hi,y)}: ${num(b.count)} cases (${num(shares[i],1)}%)</title></rect>`;
    });
    if(density.length) {
      const curve=density.map((point,i)=>xx(toUnits(point.x,y))+","+yy(smooth[i])).join(" ");
      hist+=`<polyline points="${curve}" fill="none" stroke="${mauve}" stroke-width="2.4" stroke-linejoin="round"><title>MCF kernel density estimate, scaled to bin shares</title></polyline>`;
    }
    hist+=ax.ticks.map(v=>label(xx(v),bottom+19,num(v,ax.digits))).join("")+label((left+right)/2,h-7,"Estimated effect ("+outcomes[y].units+")");
    return `<div class="l4-grid l4-density"><div><h4>Sorted effects</h4><figure class="l4-svg-box">${draw(w,h,"Ordered effect estimates in "+outcomes[y].units,qplot)}<figcaption>The vertical axis measures the effect in ${outcomes[y].units}. ${nativeSorted?"The curve samples MCF’s moving average over ordered effects at percentile intervals.":"The curve displays empirical percentiles of the ordered estimates."} The dashed line marks the overall effect.</figcaption></figure></div><div><h4>Distribution of effects</h4><figure class="l4-svg-box">${draw(w,h,"Share of the prediction sample in each estimated-effect interval",hist)}<figcaption>Green bars show the observed share of estimates in each interval. ${density.length?"The purple line is MCF’s kernel density estimate, scaled to the same bin width for comparison.":""}</figcaption></figure></div></div>`;
  }
  function clusterPlot(rows) {
    const w=460, h=228, left=53, right=w-23, top=30, bottom=h-47;
    const extent=values=>{
      const a=Math.min(...values), b=Math.max(...values);
      const pad=Math.max((b-a)*.07, Math.abs(b)*.001, .001);
      return axis(a-pad,b+pad,4);
    };
    const ax=extent(rows.map(r=>r.earnings)), ay=extent(rows.map(r=>toUnits(r.employment,"employment")));
    const x=v=>between(v,ax,left,right), y=v=>between(v,ay,bottom,top);
    let content=label(left,13,"Employment gain (pp)","start");
    content+=ax.ticks.map(v=>line(x(v),top,x(v),bottom,grid)+label(x(v),bottom+20,num(v,ax.digits))).join("");
    content+=ay.ticks.map(v=>line(left,y(v),right,y(v),grid)+label(left-7,y(v)+4,num(v,ay.digits),"end")).join("");
    const biggest=Math.max(...rows.map(r=>r.n));
    for(const r of rows){
      const px=x(r.earnings), py=y(toUnits(r.employment,"employment")), radius=16*Math.sqrt(r.n/biggest);
      content+=`<circle cx="${px}" cy="${py}" r="${radius}" fill="${teal}" stroke="white" stroke-width="1.5"><title>Cluster ${esc(r.cluster)}, ${num(r.n)} people: ${amount(r.earnings,"earnings")} earnings, ${amount(r.employment,"employment")} employment</title></circle><text x="${px}" y="${py+4}" fill="white" text-anchor="middle" font-size="12" font-weight="bold">${esc(r.cluster)}</text>`;
    }
    content+=label((left+right)/2,h-3,"Earnings gain (local currency units per month)");
    return `<figure class="l4-svg-box">${draw(w,h,"K-means cluster means for both outcomes",content)}<figcaption>Each circle marks a cluster’s average estimated effects. Its area is proportional to the number of people.</figcaption></figure>`;
  }
  panel.innerHTML = style + `
    <section class="section">
    ${sectionHead("Lecture 4 · Slides 38–39","Who benefits from the programme?","Four programme types are pooled. The comparison is participation versus no programme, measured through monthly earnings and employment in quarter 4 of 19X9.")}
    <div class="l4-facts">${data.ate.map(r=>{
      const y=r.outcome, last=data.lecture3.filter(j=>j.outcome===y && j.group==="All").map(j=>j.estimate);
       return fact(outcomes[y].name+" · overall effect",amount(r.estimate,y,true),"95% CI "+ci(r,y)+" "+outcomes[y].short+(last.length?"<br>Full-cohort Lecture 3 estimates range from "+effect(Math.min(...last),y)+" to "+amount(Math.max(...last),y)+".":""));
    }).join("")}</div>
    <article class="card"><h3>How close are the Lecture 3 and 4 estimates?</h3>
     <p>The forest targets its supported evaluation cohort. Optional DoubleML estimates use the full analysis cohort, overall and by sex.</p>
    <div class="controls l4-controls">${outcomeSel("compare-y")}${sel("compare-g","Population",{All:"All participants and controls",Women:"Women",Men:"Men"})}</div>
    <div id="l4-compare" aria-live="polite"></div></article></section>
    <section class="section">
    ${sectionHead("Lecture 4 · Slide 39","How do effects vary across groups?","A group average treatment effect (GATE) averages the estimated programme effect within a subgroup. Compare each group with the overall average for the same outcome.")}
    <article class="card"><div class="controls l4-controls">${outcomeSel("group-y")}${sel("group-f","Group by",{age:features.age,sex:features.sex,voc_deg:features.voc_deg,nation:features.nation})}${sel("group-m","Show",{level:"Group effect",diff:"Difference from overall effect"})}</div><div id="l4-groups" aria-live="polite"></div></article></section>
    <section class="section">
    ${sectionHead("Lecture 4 · Slide 40","How wide is the spread of estimated effects?","An individualized average treatment effect (IATE) is the model’s expected effect for a person with a given set of observed characteristics.")}
    <article class="card"><div class="controls l4-controls">${outcomeSel("dist-y")}</div><div id="l4-dist" aria-live="polite"></div></article></section>
    <section class="section">
    ${sectionHead("Lecture 4 · Slide 40","Which other features distinguish the clusters?","K-means groups similar pairs of estimated earnings and employment effects. Both outcomes are standardized before forming clusters so their units receive comparable weight.")}
    <article class="card"><div id="l4-clusters"></div></article></section>`;
  function compare() {
    const y=get("compare-y").value, g=get("compare-g").value;
    const mcf=g==="All" ? data.ate.find(r=>r.outcome===y) : data.gates.find(r=>r.feature==="sex" && r.outcome===y && String(r.label).toLowerCase()===g.toLowerCase());
     const prev=data.lecture3.filter(r=>r.group===g && r.outcome===y);
     const rows=[{...mcf,name:"MCF · Lecture 4",color:teal},...prev.map(r=>({...r,name:r.method+" · Lecture 3",color:mauve}))];
     if (!prev.length) {
       get("compare").innerHTML=intervalPlot(rows,y,null,"")+"<p>No compatible DoubleML comparison was supplied for this group.</p>";
       return;
     }
    const low=Math.min(...prev.map(r=>r.estimate)), high=Math.max(...prev.map(r=>r.estimate));
    let pos= "within the range of";
    if (mcf.estimate>high) pos="above all";
    if (mcf.estimate<low) pos="below all";
    const delta=Math.max(...prev.map(r=>Math.abs(mcf.estimate-r.estimate)));
     const same=rows.every(r=>r.estimate>0) ? "All estimates imply a gain. " : rows.every(r=>r.estimate<0) ? "All estimates imply a loss. " : "The signs differ across methods. ";
    const sexRows=data.gates.filter(r=>r.outcome===y && r.feature==="sex");
    const gap=sexRows.find(r=>r.label==="Men").estimate-sexRows.find(r=>r.label==="Women").estimate;
    const previousGap=prev.map(r=>{
      const bySex=data.lecture3.filter(j=>j.outcome===y && j.method===r.method);
       return bySex.find(j=>j.group==="Men")?.estimate-bySex.find(j=>j.group==="Women")?.estimate;
     }).filter(Number.isFinite);
    get("compare").innerHTML=`<p class="l4-prompt"><strong>${amount(mcf.estimate,y,true)}</strong> with MCF, ${pos} the Lecture 3 point estimates (${effect(low,y)} to ${amount(high,y)}). The largest absolute gap is ${amount(delta,y)}.</p>
    ${intervalPlot(rows,y,null,"")}
     <p class="l4-detail-line"><strong>Difference by sex.</strong> The estimated gain for men minus the estimated gain for women is ${amount(gap,y,true)} with MCF. ${previousGap.length?"Across available Lecture 3 specifications, this gap ranges from "+effect(Math.min(...previousGap),y,true)+" to "+amount(Math.max(...previousGap),y,true)+".":""}</p>
    ${expand("Compare exact estimates and standard errors",table(["Estimator","Effect ("+outcomes[y].short+")","Standard error","95% CI"],rows.map(r=>[esc(r.name),effect(r.estimate,y,true),effect(r.se,y),ci(r,y)])))}
    <p class="note l4-detail-line">${same}Lecture 3 and Lecture 4 use different estimation procedures and evaluation samples. Each interval describes one estimate. Testing a difference between estimators would require its own standard error.</p>`;
  }
  function groupView() {
    const y=get("group-y").value, f=get("group-f").value, asDiff=get("group-m").value==="diff";
    const rows=data.gates.filter(r=>r.outcome===y && r.feature===f);
    const overall=data.ate.find(r=>r.outcome===y);
    const sorted=rows.slice().sort((a,b)=>a.estimate-b.estimate), low=sorted[0], high=sorted[sorted.length-1];
    const above=rows.filter(r=>r.difference_lo>0), below=rows.filter(r=>r.difference_hi<0);
    const holm=rows.filter(r=>Number.isFinite(r.difference_p_holm) && r.difference_p_holm<.05);
    const allContrasts=data.gates.filter(r=>r.outcome===y).length;
    const rowsToPlot=rows.map(r=>({...r,name:r.label,...(asDiff?{estimate:r.difference,lo:r.difference_lo,hi:r.difference_hi}:{})}));
    const tests=above.length+below.length;
    const spans={};
    const across=["voc_deg","age","nation"].map(key=>{
      const subsets=data.gates.filter(r=>r.outcome===y && r.feature===key);
      const estimates=subsets.map(r=>r.estimate);
      spans[key]=Math.max(...estimates)-Math.min(...estimates);
      const n=subsets.filter(r=>Number.isFinite(r.difference_p_holm) && r.difference_p_holm<.05).length;
      const desc={voc_deg:"vocational education groups",age:"single-year age groups",nation:"nationality groups"}[key];
      return `${num(n)} of ${num(subsets.length)} ${desc}`;
    });
    get("groups").innerHTML=`<p class="l4-prompt">The point estimates range from <strong>${amount(low.estimate,y,true)}</strong> for ${describeGroup(low)} to <strong>${amount(high.estimate,y,true)}</strong> for ${describeGroup(high)}.</p>
    ${(f==="age"?agePlot:intervalPlot)(rowsToPlot,y,asDiff?0:overall.estimate,asDiff?"zero difference from the overall effect":"the overall effect")}
    <p class="note l4-detail-line">${num(tests)} of ${num(rows.length)} pointwise 95% intervals for the group-minus-overall difference exclude zero (${num(above.length)} above, ${num(below.length)} below). <strong>${num(holm.length)} of these groups</strong> differ from the overall effect at the 5% level after Holm correction for all ${num(allContrasts)} subgroup contrasts on this outcome. A direct comparison between two groups requires a separate test.</p>
    <p><strong>How large are the differences?</strong> The spread from the lowest to the highest estimate is ${amount(spans.age,y)} across ages, ${amount(spans.voc_deg,y)} across vocational education levels and ${amount(spans.nation,y)} across nationalities. After correction, ${across[0]}, ${across[1]} and ${across[2]} differ from the overall ${outcomes[y].name.toLowerCase()} effect.</p>
    ${expand("View group sizes, estimates and contrasts",table([features[f],"People","Group effect ("+outcomes[y].short+")","95% CI","Difference vs overall","95% CI for difference","Holm-adjusted p"],rows.map(r=>[esc(r.label),num(r.n),effect(r.estimate,y,true),ci(r,y),effect(r.difference,y,true),ci(r,y,"difference_"),probability(r.difference_p_holm)])))}`;
  }
  function distView() {
    const y=get("dist-y").value, d=data.iates[y];
    const quant=p=>d.quantiles.reduce((a,b)=>Math.abs(a.p-p)<=Math.abs(b.p-p)?a:b).value;
    const lo=quant(.1), hi=quant(.9), neg=d.negative_share;
    get("dist").innerHTML=`<div class="l4-facts">${fact("10th percentile",amount(lo,y,true),"Lower end of the central 80%")}${fact("Median",amount(quant(.5),y,true),"Half of estimated effects are smaller or equal")}${fact("90th percentile",amount(hi,y,true),"Upper end of the central 80%")}</div>
    ${iatePlots(d,y)}
    <p class="l4-prompt">The central 80% spans <strong>${amount(hi-lo,y)}</strong>. In this prediction sample of ${num(d.n)} people, ${num(neg*100,1)}% have a negative estimated effect. Sampling noise contributes to the spread, and an estimate’s sign alone cannot establish individual harm or benefit. Both outcomes share a forest whose splits were learned using earnings.</p>
    ${expand("View empirical percentiles",table(["Percentile","Effect ("+outcomes[y].short+")"],d.quantiles.map(q=>[num(q.p*100,Number.isInteger(q.p*100)?0:1),effect(q.value,y,true)])))}
    ${expand("View the histogram counts",table(["Effect interval ("+outcomes[y].short+")","Number of people","Sample share"],d.histogram.map((b,i)=>[`[${effect(b.lo,y)}, ${effect(b.hi,y)}${i===d.histogram.length-1?"]":")"}`,num(b.count),num(100*b.count/d.n,2)+"%"])))}
    `;
  }
   function clusterView() {
     const rows=data.clusters;
     if (!rows.length) {get("clusters").textContent="No effect clusters available for this fit.";return;}
    const featureKeys=Object.keys(featureNotes).filter(k=>rows.every(r=>Number.isFinite(r.features[k])));
    const options=Object.fromEntries(featureKeys.map(k=>[k,featureNotes[k][0]]));
    const earningsRank=rows.slice().sort((a,b)=>a.earnings-b.earnings);
    const low=earningsRank[0], high=earningsRank[earningsRank.length-1];
    get("clusters").innerHTML=`<h3>Average estimated gains by cluster</h3>
      <p>MCF selected ${num(rows.length)} clusters from the candidate counts ${data.audit.cluster_candidate_k.join(", ")}. The resulting silhouette score is ${num(data.audit.cluster_silhouette,3)} on a scale from −1 to 1, where higher values indicate greater separation between clusters. ${data.audit.cluster_fit_n && data.audit.cluster_fit_n < data.audit.support_n ? "Clustering and silhouette used a deterministic sample of "+num(data.audit.cluster_fit_n)+" people; other cases were assigned to the nearest standardized centroid." : ""} The table reports effects in their original units.</p>
      <div class="l4-grid">${clusterPlot(rows)}${table(["Cluster","People","Sample share","Earnings per month","Employment (pp)"],rows.map(r=>["Cluster "+esc(r.cluster),num(r.n),num(r.n/rows.reduce((s,v)=>s+v.n,0)*100,1)+"%",effect(r.earnings,"earnings",true),effect(r.employment,"employment",true)]))}</div>
      <h3>Profiles before programme participation</h3>
      <p>The lowest- and highest-earnings-gain clusters (${esc(low.cluster)} and ${esc(high.cluster)}) had average prior earnings of <strong>${num(low.features.prior_earnings)} and ${num(high.features.prior_earnings)} per month</strong>, respectively. Caseworkers had rated their baseline employment prospects at ${num(low.features.caseworker_prospects,2)} and ${num(high.features.caseworker_prospects,2)} on the 1–4 scale. Prior employment was much closer at ${num(low.features.prior_employment_months,1)} and ${num(high.features.prior_employment_months,1)} months over ten years.</p>
      <div class="controls l4-controls">${sel("cluster-f","Compare a baseline feature",options)}</div><div id="l4-profile" aria-live="polite"></div>
      ${expand("View all baseline profiles",table(["Feature",...rows.map(r=>"Cluster "+esc(r.cluster))],featureKeys.map(k=>[esc(featureNotes[k][0])+" ("+esc(featureNotes[k][1])+")",...rows.map(r=>num(r.features[k],featureNotes[k][2]))]))+"<p class='small'>Prior earnings and months employed refer to the ten years before 19X1. The caseworker score rates employment prospects without a programme, from 1 (very bad) to 4 (very good).</p>")}
      <p class="note l4-detail-line">These profile means can motivate follow-up subgroup analysis. They do not establish that intervening on a baseline feature changes programme gains. Cluster-level averages do not determine the best assignment for any individual.</p>`;
    function profile() {
      const k=get("cluster-f").value, [name,unit,d]=featureNotes[k];
      const ordered=rows.slice().sort((a,b)=>a.features[k]-b.features[k]), low=ordered[0], high=ordered[ordered.length-1];
      get("profile").innerHTML=`<p class="l4-prompt">Mean ${esc(name.toLowerCase())} ranges from <strong>${num(low.features[k],d)} ${esc(unit)}</strong> in cluster ${esc(low.cluster)} to <strong>${num(high.features[k],d)} ${esc(unit)}</strong> in cluster ${esc(high.cluster)}. Their average earnings effects are ${amount(low.earnings,"earnings",true)} and ${amount(high.earnings,"earnings",true)}, respectively.</p>`;
    }
    get("cluster-f").addEventListener("change",profile);profile();
  }
  for (const id of ["compare-y","compare-g"]) get(id).addEventListener("change",compare);
  for (const id of ["group-y","group-f","group-m"]) get(id).addEventListener("change",groupView);
  get("dist-y").addEventListener("change",distView);
  window.matchMedia("(max-width: 540px)").addEventListener("change",()=>{compare();groupView();});
  compare();groupView();distView();clusterView();
}
