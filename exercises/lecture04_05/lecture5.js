function renderLecture5(data) {
  const host = document.getElementById("panel-lecture5");
  const {meta, policies, baselines, contrasts} = data;
  const nameOfSet = {restricted: "Skills & work history", expanded: "Sex & nationality allowed"};
  const armNames = ["No programme", "Training", "Employment programme"];
  const shortName = {restricted: "Skills & history", expanded: "Expanded set"};
  const integers = new Intl.NumberFormat("en", {maximumFractionDigits: 0});
  const decimals = new Intl.NumberFormat("en", {minimumFractionDigits: 1, maximumFractionDigits: 1});
  const escape = value => String(value).replace(/[&<>"']/g, char => (
    {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[char]
  ));
  const number = value => Number.isFinite(value) ? decimals.format(value) : "n/a";
  const signed = value => Number.isFinite(value) ? (value > 0 ? "+" : "") + number(value) : "n/a";
  const percent = value => Number.isFinite(value) ? number(100 * value) + "%" : "n/a";
  const ci = (lo, hi) => Number.isFinite(lo) && Number.isFinite(hi) ? "[" + number(lo) + ", " + number(hi) + "]" : "n/a";
  const label = policy => nameOfSet[policy.set] + " · level " + policy.depth;
  const byId = id => policies.find(p => p.id === id);
  const bySpec = (set, depth) => policies.find(p => p.set === set && p.depth === depth);
  const ordered = ["restricted", "expanded"].flatMap(set => [2, 3].map(depth => bySpec(set, depth)));
  const best = ordered.reduce((a, b) => a.test.value >= b.test.value ? a : b);
  const bestFixed = baselines.find(b => b.id === meta.best_fixed_train);
  const armColor = index => ["#c9cec8", "#147766", "#915a91"][index];
  const featureText = name => (meta.feature_labels[name] || name).trim();
  const normConditions = leaf => (leaf.conditions || []).map(s => String(s).trim()).filter(Boolean);
  function compare(a, b) {
    const direct = contrasts.find(c => c.a === a.id && c.b === b.id);
    if (direct) return direct;
    const reverse = contrasts.find(c => c.b === a.id && c.a === b.id);
    return reverse
      ? {diff: -reverse.diff, lo: -reverse.hi, hi: -reverse.lo}
      : {diff: a.test.value - b.test.value};
  }
  function compactInterval(result) {
    if (!Number.isFinite(result.lo) || !Number.isFinite(result.hi)) return "";
    return '<span class="p5-interval">95% CI ' + ci(result.lo, result.hi) + '</span>';
  }
  function compareRow(title, a, b) {
    const diff = compare(a, b);
    const changed = Number.isFinite(diff.disagreement_count)
      ? '<span class="p5-interval">' + integers.format(diff.disagreement_count) + ' assignments change ('
        + percent(diff.disagreement_share) + ').</span>' : '';
    return '<li><span>' + escape(title) + '</span><strong>' + signed(diff.diff)
      + '</strong>' + compactInterval(diff) + changed + '</li>';
  }
  function summarize(pairs) {
    const values = pairs.map(([a,b]) => compare(a,b));
    if (values.every(v => Number.isFinite(v.lo) && Number.isFinite(v.hi))) {
      const spanning = values.filter(v => v.lo <= 0 && v.hi >= 0).length;
      if (spanning === values.length) return "Both intervals include zero on the held-out sample.";
      if (values[0].lo === 0 && values[0].hi === 0 && values[1].hi < 0) {
        return "The two skills-and-history rules give identical assignments. With sensitive attributes available, the deeper tree gains in training but loses earnings on the holdout.";
      }
      if (values.every(v => v.lo > 0)) return "Both intervals lie above zero on the held-out sample.";
      if (values.every(v => v.hi < 0)) return "Both intervals lie below zero on the held-out sample.";
      if (spanning === 1) return "One of the two intervals includes zero on the held-out sample.";
      return "The two comparisons point in different directions on the held-out sample.";
    }
    return "These are held-out point estimates from the same people.";
  }
  const restricted2 = bySpec("restricted",2), restricted3 = bySpec("restricted",3);
  const expanded2 = bySpec("expanded",2), expanded3 = bySpec("expanded",3);
  const setPairs = [[expanded2,restricted2],[expanded3,restricted3]];
  const depthPairs = [[restricted3,restricted2],[expanded3,expanded2]];

  const styles = `
    #panel-lecture5 .p5-lede{max-width:79ch}
    #panel-lecture5 .p5-metric-table th:not(:first-child),#panel-lecture5 .p5-metric-table td:not(:first-child){text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
    #panel-lecture5 .p5-metric-table .p5-group th{text-align:left;font-size:.78rem;letter-spacing:.045em;color:var(--muted,#59665f);background:var(--canvas,#f1f3ef);padding-top:.65rem;padding-bottom:.65rem}
    #panel-lecture5 .p5-metric-table tr.p5-strong{background:rgba(26,117,94,.055)}
    #panel-lecture5 .p5-metric-table tbody small{display:block;font:inherit;font-weight:400;color:var(--muted,#53625d);font-size:.74rem}
    #panel-lecture5 .p5-cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
    #panel-lecture5 .p5-cards h4{margin:0 0 .35rem;font-size:1.08rem}
    #panel-lecture5 .p5-cards p{margin:.25rem 0 .8rem;line-height:1.48}
    #panel-lecture5 .p5-pairs{list-style:none;padding:0;margin:.6rem 0 .9rem}
    #panel-lecture5 .p5-pairs li{display:grid;grid-template-columns:1fr auto;gap:.08rem .5rem;padding:.48rem 0;border-top:1px solid var(--line,#d7ded7);font-variant-numeric:tabular-nums}
    #panel-lecture5 .p5-pairs strong{text-align:right;font-size:1.06rem}
    #panel-lecture5 .p5-interval{grid-column:1 / -1;font-size:.8rem;color:var(--muted,#53645b)}
    #panel-lecture5 .p5-legend{display:flex;gap:.55rem 1.1rem;flex-wrap:wrap;align-items:center;margin:.8rem 0}
    #panel-lecture5 .p5-legend span,#panel-lecture5 .p5-arm{display:inline-flex;gap:.38rem;align-items:center;font-size:.88rem}
    #panel-lecture5 .p5-key{display:inline-block;inline-size:.72rem;block-size:.72rem;flex:none;border:1px solid #0002;border-radius:2px;background:var(--arm)}
    #panel-lecture5 .p5-bar-row{display:grid;grid-template-columns:minmax(8.5rem,13rem) 1fr;align-items:center;gap:.5rem 1rem;padding:.55rem 0;border-bottom:1px solid var(--line,#d7ded7)}
    #panel-lecture5 .p5-bar-row:last-child{border-bottom:0}
    #panel-lecture5 .p5-bar-label{font-size:.87rem;font-weight:650}
    #panel-lecture5 .p5-bar{height:1.25rem;display:flex;background:#e2e6e0;border-radius:3px;overflow:hidden}
    #panel-lecture5 .p5-bar span{display:block;min-width:0}
    #panel-lecture5 .p5-bar-values{grid-column:2;color:var(--muted,#53625b);font-size:.82rem;font-variant-numeric:tabular-nums;display:flex;flex-wrap:wrap;gap:.15rem 1rem}
    #panel-lecture5 .p5-bar-values span{white-space:nowrap}
    #panel-lecture5 .p5-fine{font-size:.85rem;line-height:1.5;color:var(--muted,#53625b);max-width:88ch}
    #panel-lecture5 .p5-rule-table{width:100%}
    #panel-lecture5 .p5-rule-table td:first-child{min-width:14rem}
    #panel-lecture5 .p5-condition{display:inline-block;line-height:1.55;color:var(--ink,#20392f)}
    #panel-lecture5 .p5-effective{padding-inline-start:1.3rem;margin-block:.8rem 1rem}
    #panel-lecture5 .p5-and{color:var(--muted,#53625b);font-size:.78rem;margin:0 .4rem}
    #panel-lecture5 .p5-rules-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:.25rem .8rem;margin:1rem 0 .5rem}
    #panel-lecture5 .p5-rules-head h4{margin:0}
    #panel-lecture5 .p5-rule-table td:nth-child(n+3),#panel-lecture5 .p5-rule-table th:nth-child(n+3){text-align:right;font-variant-numeric:tabular-nums}
    #panel-lecture5 .p5-rules-panel{margin-top:.9rem}
    #panel-lecture5 .p5-print-only{display:none}
    @media(max-width:720px){#panel-lecture5 .p5-cards{grid-template-columns:1fr}#panel-lecture5 .p5-bar-row{grid-template-columns:1fr}#panel-lecture5 .p5-bar-values{grid-column:1}}
    @media print{#panel-lecture5 .p5-print-only{display:block}#panel-lecture5 .p5-screen-only{display:none}#panel-lecture5 .p5-rule-table{font-size:8pt}#panel-lecture5 .p5-cards{display:block}#panel-lecture5 .p5-cards>.card{margin:.3rem 0}#panel-lecture5 .p5-rules-panel{break-inside:avoid}#panel-lecture5 .p5-bar{print-color-adjust:exact}}
  `;
  function colourKey(i) {
    return '<i class="p5-key" aria-hidden="true" style="--arm:' + armColor(i) + '"></i>';
  }
  function settingsFeatures() {
    const base = meta.feature_sets.restricted, additions = meta.feature_sets.expanded.filter(v => !base.includes(v));
    const list = arr => arr.map(name => '<span title="' + escape(name) + '">' + escape(featureText(name)) + '</span>').join(', ');
    return '<p><strong>Skills &amp; work history.</strong> ' + list(base) + '.</p>'
      + '<p><strong>Expanded set.</strong> The same inputs, plus ' + list(additions)
      + '. This tests the value of allowing sensitive attributes. Work-history variables can also proxy for group membership.</p>';
  }
  function tableRow(row, rowLabel, bestRow) {
    const gain = row.test.gain_vs_none;
    return '<tr' + (bestRow ? ' class="p5-strong"' : '') + '><th scope="row">' + escape(rowLabel)
      + (row.id === 'employment' ? '<small>Requires extrapolation for graduates</small>' : '')
      + '</th><td>' + number(row.train.value) + '</td><td>' + number(row.test.value)
      + (Number.isFinite(row.test.lo) ? '<small>' + ci(row.test.lo,row.test.hi) + '</small>' : '')
      + '</td><td>' + signed(gain)
      + (Number.isFinite(row.test.gain_lo) ? '<small>' + ci(row.test.gain_lo,row.test.gain_hi) + '</small>' : '')
      + '</td></tr>';
  }
  function shareRows(sample) {
    return ordered.map(p => {
      const shares = p[sample].shares, title = shortName[p.set] + ' · level ' + p.depth;
      const bars = shares.map((s,i) => '<span style="width:' + (100*s) + '%;background:' + armColor(i) + '"></span>').join('');
      const vals = shares.map((s,i) => '<span>' + escape(armNames[i]) + ' ' + percent(s) + '</span>').join('');
      return '<div class="p5-bar-row"><div class="p5-bar-label">' + escape(title)
        + '</div><div class="p5-bar" aria-hidden="true">' + bars + '</div><div class="p5-bar-values">' + vals + '</div></div>';
    }).join('');
  }
  function rulesMarkup(p) {
    const rows = p.leaves.map(leaf => {
      const words = normConditions(leaf);
      const path = words.length
        ? words.map(x => '<span class="p5-condition">' + escape(x) + '</span>').join('<span class="p5-and">and</span>')
        : 'Everyone';
      return '<tr><td>' + path + '</td><td><span class="p5-arm">' + colourKey(leaf.action)
        + escape(armNames[leaf.action]) + '</span></td><td>' + integers.format(leaf.n_train)
        + '</td><td>' + integers.format(leaf.n_test) + '</td></tr>';
    }).join('');
    function actions(node) {
      if ('action' in node) return [node.action];
      return [...new Set([...actions(node.left), ...actions(node.right)])];
    }
    function effective(node, path) {
      const possible = actions(node);
      if (possible.length === 1) {
        return '<li><strong>' + escape(armNames[possible[0]]) + '</strong> '
          + (path.length ? 'if ' + path.map(escape).join(' and ') : 'for everyone') + '.</li>';
      }
      const feature = featureText(node.feature);
      const codes = meta.code_labels[node.feature];
      let left, right;
      if (codes) {
        const branchLabels = direction => Object.entries(codes).filter(([code]) => {
          const inside = node.categories ? node.categories.some(v => String(v) === code) : +code <= node.threshold;
          return inside === direction;
        }).map(([,v]) => v).join(' or ');
        left = feature.toLowerCase() + ' is ' + branchLabels(true);
        right = feature.toLowerCase() + ' is ' + branchLabels(false);
      } else {
        const limit = String(node.threshold);
        left = feature.toLowerCase() + ' ≤ ' + limit;
        right = feature.toLowerCase() + ' > ' + limit;
      }
      return effective(node.left,[...path,left]) + effective(node.right,[...path,right]);
    }
    const summary = '<ul class="p5-effective">' + effective(p.tree, []) + '</ul>';
    return '<div class="p5-rules-panel"><div class="p5-rules-head"><h4>' + escape(label(p)) + '</h4>'
      + '<span class="p5-fine">' + integers.format(p.leaves.length) + ' terminal groups</span></div>'
      + summary + '<details><summary>All fitted paths and group sizes</summary><div class="table-wrap"><table class="p5-rule-table" aria-label="Decision paths for ' + escape(label(p))
      + '"><thead><tr><th scope="col">If every condition holds</th><th scope="col">Assign</th><th scope="col">Train n</th>'
      + '<th scope="col">Held-out n</th></tr></thead><tbody>' + rows + '</tbody></table></div></details></div>';
  }
  function subgroupShares(p) {
    const groups = (p.test_subgroups || []).map(group =>
      '<tr><th scope="row">' + escape(featureText(group.variable)) + ' · ' + escape(group.label)
      + '</th><td class="num">' + integers.format(group.n) + '</td>'
      + group.shares.map(s => '<td class="num">' + percent(s) + '</td>').join('') + '</tr>'
    ).join('');
    return '<details><summary>Held-out allocation by sex and nationality</summary>'
      + '<p class="p5-fine">Each row shows recommendations for people in that group, including any differences that arise indirectly when a tree uses work history. These shares describe allocation. A fairness assessment also needs agreed criteria and evidence about outcomes.</p>'
      + '<div class="table-wrap"><table aria-label="Subgroup allocations for ' + escape(label(p))
      + '"><thead><tr><th scope="col">Group</th><th scope="col" class="num">People</th>'
      + armNames.map(s => '<th scope="col" class="num">' + escape(s) + '</th>').join('')
      + '</tr></thead><tbody>' + groups + '</tbody></table></div></details>';
  }
  function supportNote() {
    const original = expanded3.test;
    if (!Number.isFinite(original.unsupported_degree_action_count)) return '';
    const fixedEmployment = baselines.find(b => b.id === 'employment');
    const note = '<p class="note"><strong>Some assignments have no historical comparison group.</strong> No university graduate in the source data received an employment programme. Universal assignment to employment therefore extrapolates for '
      + integers.format(fixedEmployment.test.unsupported_degree_action_count) + ' held-out graduates. The expanded level-3 tree assigns '
      + integers.format(original.unsupported_degree_action_count) + ' such graduates to employment, compared with '
      + integers.format(expanded2.test.unsupported_degree_action_count) + ' under expanded level 2. Its estimated value for those people depends on predictions beyond the observed treatment data. The confidence interval does not capture this uncertainty.</p>';
    const sensitivity = (data.support_refits || []).find(p => p.id === 'supported_expanded_3');
    if (!sensitivity) return note;
    const comparison = compare(sensitivity, expanded2);
    return note + '<p><strong>Support sensitivity.</strong> Re-estimating the expanded level-3 tree with the unsupported degree–programme combination excluded gives held-out earnings of <strong>'
      + number(sensitivity.test.value) + '</strong>. Compared with expanded level 2, the paired difference is <strong>'
      + signed(comparison.diff) + '</strong> (95% CI ' + ci(comparison.lo,comparison.hi) + '). The four main specifications above retain the original exercise settings.</p>';
  }
  const bestGainFixed = compare(best, bestFixed);
  const bestLine = escape(label(best)) + ' has the highest held-out value of the four fitted trees ('
    + number(best.test.value) + '). The best constant allocation on the training sample was “' + escape(bestFixed.label)
    + '”. The tree’s held-out gain over that benchmark is <strong>' + signed(bestGainFixed.diff) + '</strong> per person per month.'
    + (Number.isFinite(bestGainFixed.lo) ? ' Paired 95% CI ' + ci(bestGainFixed.lo, bestGainFixed.hi) + '.' : '');
  const subgroup = (groupTitle, rows) =>
    '<tbody><tr class="p5-group"><th colspan="4" scope="rowgroup">' + groupTitle + '</th></tr>' + rows + '</tbody>';
  const comparisons = '<div class="p5-cards"><article class="card"><h4>Does the choice of variables matter?</h4>'
    + '<p>Change in held-out earnings when the tree can also use sex and nationality.</p><ul class="p5-pairs">'
    + compareRow("Level 2", ...setPairs[0]) + compareRow("Level 3", ...setPairs[1]) + '</ul><p class="p5-fine">'
    + summarize(setPairs) + '</p></article><article class="card"><h4>Does tree depth matter?</h4>'
    + '<p>Change in held-out earnings when a level-3 tree replaces a level-2 tree.</p><ul class="p5-pairs">'
    + compareRow(shortName.restricted, ...depthPairs[0]) + compareRow(shortName.expanded, ...depthPairs[1])
    + '</ul><p class="p5-fine">' + summarize(depthPairs) + '</p></article></div>';
  const selected = best;
  host.innerHTML = `
    <style>${styles}</style>
    <header class="section-head"><p class="eyebrow">Lecture 5 · Policy learning</p>
      <h2>Who should receive each programme?</h2>
      <p class="p5-lede">An employment office can offer training, offer an employment programme, or assign no programme. Four policy trees use baseline characteristics to choose the arm with the highest estimated average monthly earnings in Q4 of 19X9.</p>
    </header>
    <section class="section" aria-labelledby="p5-performance">
      <h3 id="p5-performance">How much do the rules earn?</h3>
      <p class="callout">${bestLine}</p>
      <p class="p5-lede">Welfare is mean earnings per eligible person in local currency per month. The held-out sample contains ${integers.format(meta.n_test)} people whose outcomes were reserved for evaluation. The same people are used to compare every rule.</p>
      <div class="table-wrap"><table class="p5-metric-table" aria-label="Policy values and held-out gains over no programme">
        <thead><tr><th scope="col">Assignment rule</th><th scope="col">In-sample value</th><th scope="col">Held-out value<br><small>95% CI</small></th><th scope="col">Held-out gain vs none<br><small>95% CI</small></th></tr></thead>
        ${subgroup("Learned trees", ordered.map(p => tableRow(p,label(p),p === best)).join(""))}
        ${subgroup("Reference allocations", baselines.map(b => tableRow(b,b.label,false)).join(""))}</table></div>
      <p class="p5-fine">Learned and constant rules use doubly robust scores. The observed allocation uses actual earnings. The intervals describe sampling uncertainty for these fitted rules, conditional on training. Ranking four estimates on the same holdout makes the largest estimate an exploratory comparison.</p>
    </section>
    <section class="section" aria-labelledby="p5-differences"><h3 id="p5-differences">What does additional flexibility buy?</h3>
      ${comparisons}
      <p class="p5-fine">Differences use paired scores on the held-out sample. They are measured in local currency per person per month. Pointwise 95% intervals do not adjust for multiple comparisons.</p>
      ${supportNote()}
    </section>
    <section class="section" aria-labelledby="p5-alloc"><h3 id="p5-alloc">Where do the places go?</h3>
      <p>Each row allocates the full sample across three arms. Training combines T1 and T2. The employment programme combines E1 and E2.</p>
      <div class="controls p5-screen-only"><label for="p5-sample">Show allocation shares</label><select id="p5-sample"><option value="test">Held-out sample</option><option value="train">Policy training sample</option></select></div>
      <div class="p5-legend">${armNames.map((name,i) => '<span>' + colourKey(i) + escape(name) + '</span>').join('')}</div>
      <div id="p5-shares" class="p5-screen-only" aria-live="polite">${shareRows("test")}</div>
      <div class="p5-print-only"><h4>Policy training sample</h4>${shareRows("train")}<h4>Held-out sample</h4>${shareRows("test")}</div>
    </section>
    <section class="section" aria-labelledby="p5-rules"><h3 id="p5-rules">Follow a decision rule</h3>
      ${settingsFeatures()}
      <p class="p5-fine">These restrictions apply to the variables a caseworker uses for assignment. The common outcome model can adjust for a broader set of pre-programme characteristics.</p>
      <div class="controls p5-screen-only"><label for="p5-tree">Inspect tree</label><select id="p5-tree">${ordered.map(p => '<option value="' + escape(p.id) + '"' + (p === selected ? ' selected' : '') + '>' + escape(label(p)) + '</option>').join('')}</select></div>
      <div id="p5-paths" class="p5-screen-only" aria-live="polite">${rulesMarkup(selected) + subgroupShares(selected)}</div>
      <div class="p5-print-only">${ordered.map(rulesMarkup).join('')}</div>
      <details><summary>How to read the split variables and tree levels</summary>
        <p>Both prior earnings and unemployment refer to the ten years before 19X1. Earnings are measured in local currency per month. Vocational degree is coded 0 for no degree, 1 for a degree below university level, and 2 for a university degree.</p>
        <p>The source codes sex as 1 for women and 2 for men, and nationality as 1 local, 2 other European, 3 Asian, 4 African, and 5 American. A category set groups exactly the listed codes. A level-2 tree allows up to two splits along a path (four terminal groups), and a level-3 tree allows up to three (eight terminal groups).</p>
      </details>
    </section>
    <section class="section" aria-labelledby="p5-reading"><h3 id="p5-reading">Reading the policy estimates</h3>
      <p>First-stage forests used ${integers.format(meta.n_nuisance)} people to estimate earnings under each arm and the probability of receiving it. The policy trees learned their allocation rules on ${integers.format(meta.n_train)} further people. Each held-out person has observed earnings under one actual programme and estimated counterfactual earnings under the alternatives.</p>
      <details><summary>How does a doubly robust score value a policy?</summary>
        <p>Start with predicted earnings under the recommended programme. If the individual actually received it, correct that prediction using their observed earnings error divided by their estimated probability of receiving the programme. Average these scores across people to value the rule.</p>
        <p>The name refers to the two models of conditional earnings and assignment probability. Under overlap and conditional exchangeability, a correct model of either component can identify the policy’s value. For this run assignment probabilities in the correction have a lower bound of ${percent(meta.propensity_floor)}.</p>
      </details>
      <p>Programme assignment depended on caseworker judgement. A causal interpretation requires adequate overlap and adjustment for the factors affecting both assignment and earnings. This exercise maximises gross earnings. Programme costs, available places, and distributional objectives would change a planner’s choice.</p>
    </section>`;
  host.querySelector("#p5-sample").addEventListener("change", event => {
    host.querySelector("#p5-shares").innerHTML = shareRows(event.target.value);
  });
  host.querySelector("#p5-tree").addEventListener("change", event => {
    const tree = byId(event.target.value);
    host.querySelector("#p5-paths").innerHTML = rulesMarkup(tree) + subgroupShares(tree);
  });
}
