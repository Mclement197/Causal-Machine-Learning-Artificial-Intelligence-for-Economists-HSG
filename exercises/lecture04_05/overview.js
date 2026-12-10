function renderReportSummary(report) {
  const { audit, lecture4, lecture5 } = report;
  const integer = n => n.toLocaleString("en-US", {maximumFractionDigits: 0});
  const decimal = (x, d = 1) => x.toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d});
  const signed = (x, d = 1) => (x > 0 ? "+" : "") + decimal(x, d);
  const esc = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  function kpi(label, value, detail) {
    return `<article class="kpi"><span class="label">${label}</span><strong class="value">${value}</strong><span class="detail">${detail}</span></article>`;
  }
  const first = lecture4.ate.find(r => r.outcome === "earnings");
  const employment = lecture4.ate.find(r => r.outcome === "employment");
  const [untreated, treated] = audit.raw;
  const exercise4 = lecture4.audit;
  const policy = lecture5.meta;
  const policies = [...lecture5.policies].sort((a,b) => b.test.value - a.test.value);
  const best = policies[0];
  const testValue = best.test.value;
  const settings = {restricted:"Restricted variables", expanded:"Expanded variables"};
  const bestLabel = `${settings[best.set]}, depth ${best.depth}`;
  const allTraining = lecture5.baselines.find(row => row.id === "training");
  const restricted = policies.find(row => row.set === "restricted" && row.depth === 2);
  const expanded = policies.find(row => row.set === "expanded" && row.depth === 2);
  const improvement = lecture5.contrasts.find(r => r.a === expanded.id && r.b === restricted.id);
  function mixChart(row, label) {
    const shares = row.test.shares.map(s => 100 * s);
    const colours = ["#9aa79c", "#116854", "#78638e"];
    const names = ["no programme", "training", "employment programme"];
    return `<div style="margin:12px 0"><strong style="display:block;font-size:13px">${label}</strong>
      <div style="display:flex;overflow:hidden;border-radius:3px;height:12px;margin:4px 0" aria-hidden="true">${shares.map((s,i) => `<i style="display:block;background:${colours[i]};width:${s}%"></i>`).join("")}</div>
      <div class="caption">${shares.map((s,i) => s ? decimal(s, s === 100 ? 0 : 1) + "% " + names[i] : "").filter(Boolean).join(" · ")}</div></div>`;
  }
  const draw = (id, html) => { document.getElementById("panel-" + id).innerHTML = html; };
  const gap = treated.earnings - untreated.earnings;
  const cTraining = audit.arms[1].n + audit.arms[2].n;
  const cEmployment = audit.arms[3].n + audit.arms[4].n;
  const rows = audit.arms.map(arm => `<tr><td>${arm.code}</td><th scope="row">${arm.name}</th><td>${arm.code ? "Participated" : "No programme"}</td><td>${arm.code === 0 ? "No programme" : arm.code <= 2 ? "Training" : "Employment"}</td><td class="num">${integer(arm.n)}</td><td class="num">${decimal(100 * arm.n / audit.n)}%</td></tr>`).join("");
  draw("overview", `
    <section class="section">
      <header class="section-head"><span class="eyebrow">Results at a glance</span><h2>What programme participation changed</h2>
      <p>For ${integer(audit.n)} eligible jobseekers aged ${audit.age.join(" to ")}, the study links programmes starting in 19X3 to employment and earnings in the final quarter of 19X9.</p></header>
      <div class="kpi-grid">
        ${kpi("Effect on monthly earnings", signed(first.estimate, 0), `Local currency per person · 95% CI ${decimal(first.lo,0)} to ${decimal(first.hi,0)}`)}
        ${kpi("Effect on employment", signed(100 * employment.estimate) + " pp", `Percentage points · 95% CI ${decimal(100*employment.lo)} to ${decimal(100*employment.hi)}`)}
        ${kpi("Highest held-out policy value", integer(testValue), `Average monthly earnings · ${bestLabel}${allTraining ? " · "+signed(testValue - allTraining.test.value,0)+" versus training everyone" : ""}`)}
      </div>
      <div class="caption">The first two figures compare any programme with no programme using the Lecture 4 forest. The third is an estimated earnings <em>level</em> under one Lecture 5 allocation rule. See Lecture 5 for paired confidence intervals on differences between rules.</div>
    </section>
    <section class="section"><div class="grid-2">
      <article class="card"><span class="eyebrow">Lecture 4 · Estimation</span><h3>Why the raw earnings gap is misleading</h3>
      <p>Participants earned ${integer(treated.earnings)} per month on average. Nonparticipants earned ${integer(untreated.earnings)}. That raw difference of ${signed(gap,1)} compares people with different employment histories and prospects. After adjusting for baseline characteristics, the forest estimates an average effect of <strong>${signed(first.estimate,0)}</strong> on its supported evaluation cohort.</p>
      <a href="#lecture4" data-panel-link="lecture4">Compare groups, estimators and individualised effects</a></article>
      <article class="card"><span class="eyebrow">Lecture 5 · Allocation</span><h3>Which jobseekers switch programmes?</h3>
      <p>In the depth-2 comparison, allowing sex and nationality changes the rule. The expanded tree uses sex and vocational education. Its estimated gain is <strong>${signed(improvement.diff,0)} per month</strong> over the restricted rule on ${integer(policy.n_test)} held-out people (paired 95% CI ${decimal(improvement.lo,0)} to ${decimal(improvement.hi,0)}).</p>
      ${mixChart(restricted, "Skills and work history")}${mixChart(expanded, "Sex and nationality also available")}
      <a href="#lecture5" data-panel-link="lecture5">Explore the four allocation rules and their uncertainty</a></article>
    </div></section>`);

  draw("methods", `
    <section class="section"><header class="section-head"><span class="eyebrow">Data &amp; methods</span><h2>From programme records to estimates</h2>
    <p>The sample contains ${integer(audit.n)} people eligible on 2 January 19X3. Caseworkers received clients randomly, then chose programmes using information about skills, prior work, local demand and clients’ prospects.</p></header>
    <div class="table-wrap"><table><caption>Historical participation and the treatment definitions used in each exercise</caption><thead><tr><th>PTYPE</th><th>Original programme</th><th>Lecture 4</th><th>Lecture 5</th><th class="num">People</th><th class="num">Share</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="caption">Lecture 4 pools ${integer(treated.n)} participants. Lecture 5 keeps training (${integer(cTraining)}) separate from employment programmes (${integer(cEmployment)}). Each pooled category represents a mix of the two historical subprogrammes.</p></section>
    <section class="section"><header class="section-head"><h3>Checks that affect the interpretation</h3></header>
    <div class="table-wrap"><table><thead><tr><th scope="col">Check</th><th scope="col">Finding and handling</th></tr></thead><tbody>
      <tr><th scope="row">File identity</th><td>${integer(audit.n)} rows, ${integer(audit.cols)} columns, ${integer(audit.ids)} unique person IDs, ${integer(audit.duplicates)} duplicate records and ${integer(audit.missing)} missing cells. ${audit.copy_matches ? "The copies in data/ and exercises/ have the same SHA-256 after normalising line endings to LF." : "The analysis reads data/ALMP_data.csv."}</td></tr>
      <tr><th scope="row">Cancelled assignments</th><td>${integer(audit.n_cancelled)} people had an assignment cancelled. ${integer(audit.cancelled_in_none)} have PTYPE 0 and stay in the no-programme arm for the participation estimand. Cancellation flags and planned duration are excluded from the predictors.</td></tr>
      <tr><th scope="row">Employment coding</th><td><code>EMPLX9_4 = 1</code> means employed. Codes 2 (unemployed) and 3 (neither) score zero. ${integer(audit.positive_earnings_not_employed)} people classified as unemployed or neither had positive monthly earnings in the quarter. Using earnings as an employment flag would misclassify them.</td></tr>
      <tr><th scope="row">Earnings units</th><td><code>EARNX9_4</code> measures average monthly earnings in Q4 of 19X9, in anonymised local currency. All programme costs fall outside the exercise’s earnings objective.</td></tr>
      <tr><th scope="row">Historical employment</th><td>The dictionary says <code>EM_X0</code>. The CSV uses <code>EMPL_X0</code>. Lecture 3’s column selection skipped that name. For all ${integer(audit.months_sum_120)} people, pre-period employment, unemployment and time out of the labour force sum to 120 months. Any two counts recover the third.</td></tr>
      <tr><th scope="row">A missing treatment comparison</th><td>Of ${integer(audit.degree_n)} university graduates, ${integer(audit.degree_in_employment_programme)} participated in an employment programme. An estimated policy value for assigning graduates to this arm relies on extrapolation. The highest-scoring depth-2 rule avoids this unsupported assignment. The Lecture 5 tab identifies which alternatives use it.</td></tr>
      <tr><th scope="row">Information at assignment</th><td>Both exercises use pretreatment information for adjustment. Later outcomes, the identifier, cancellation flags and programme duration stay out of the predictor sets. The rules in Lecture 5 have access to fewer variables than its adjustment models.</td></tr>
    </tbody></table></div></section>
    <section class="section"><div class="grid-2">
    <article class="card"><h3>When the effects have a causal interpretation</h3>
    <p>The estimates assume that the measured baseline variables account for differences in how people were assigned, that comparable people could receive each relevant programme, and that one person’s participation does not change another’s outcome. Random allocation to caseworkers alone does not randomise programme participation.</p>
    <p>The pooled comparisons also assume the historical mix of programme versions remains meaningful. Changing that mix, scaling programme capacity or including costs could change the policy ranking.</p></article>
    <article class="card"><h3>Who enters each estimate?</h3>
    <p><strong>Lecture 4.</strong> ${integer(exercise4.train_n)} people entered model training. The forest predicted effects for ${integer(exercise4.support_n)} of ${integer(exercise4.evaluation_n)} held-out people after the overlap check. The Lecture 4 tab reports the size of each subgroup.</p>
    <p><strong>Lecture 5.</strong> ${integer(policy.n_nuisance)} people estimated assignment probabilities and expected outcomes, ${integer(policy.n_train)} trained the four rules and ${integer(policy.n_test)} evaluated them. Each person belongs to one partition.</p></article>
    </div>
    <details><summary>Model settings and adjustment variables</summary>
      <h4>Lecture 4 · Modified causal forest</h4>
      <p>MCF ${esc(exercise4.mcf_version)}, ${integer(exercise4.trees)} trees, split seed ${integer(exercise4.seed)}. Of the training cohort, ${integer(exercise4.propensity_fit_n)} estimated treatment probabilities, ${integer(exercise4.local_centering_fit_n)} estimated the baseline conditional outcomes used for centering and ${integer(exercise4.forest_fit_n)} entered the honest forest. The forest learns splits for earnings and uses the same neighborhoods to estimate both outcomes.</p>
      <p>The binary overlap cutoff is ${decimal(100*exercise4.minimum_propensity)}% per arm. The estimated participation probability among evaluated cases ranges from ${decimal(100*exercise4.propensity_quantiles["0"])}% to ${decimal(100*exercise4.propensity_quantiles["1"])}%. Cluster analysis standardises the two predicted effects so that earnings units do not dominate employment probabilities.</p>
      <p><strong>Adjustment fields</strong> · <code>${esc([...exercise4.variables_ordered, ...exercise4.variables_unordered].join(", ").toUpperCase())}</code></p>
      <h4>Lecture 5 · Multi-action policy learning</h4>
      <p>Each first-stage forest uses ${integer(policy.rf_trees)} trees. The policy search in MCF uses a grid of ${integer(policy.grid)} candidate evaluation points and a minimum of ${integer(policy.min_leaf_size)} training people per terminal group. Optimality refers to the fitted scores and the search settings. No cost or capacity constraint enters the four assigned comparisons.</p>
      <p><strong>Adjustment fields</strong> · <code>${esc(policy.nuisance_covariates.join(", "))}</code></p>
    </details></section>
    <section class="section"><header class="section-head"><h3>Reproduce the report</h3><p>From the repository root, use the checked-in environment and run these commands in order. The final command rebuilds this HTML from the aggregate JSON files.</p></header>
    <pre><code id="reproduce-commands">uv sync --locked
uv run python exercises/lecture04/solve.py
uv run python exercises/lecture05/solve.py
uv run python exercises/lecture04_05/build_dashboard.py</code></pre>
    <div class="controls"><button type="button" id="download-exercise-results">Download aggregate results (JSON)</button></div>
    <details><summary>Course sources and data fingerprint</summary><ul>
    <li>Michael Lechner, <em>Causal Machine Learning &amp; Artificial Intelligence for Economists</em>. Lecture 4 slides 38–40 and Lecture 5 slides 45–47 specify the empirical tasks.</li>
    <li><code>ALMP_data_info.pdf</code> defines fields, coding and observation dates. <code>ALMP_inst_info.pdf</code> describes the four programmes and the caseworker assignment process.</li>
    <li><code>data/ALMP_data.csv</code> is the analysis input. SHA-256 after normalising line endings to LF <code>${esc(audit.sha256)}</code>.</li>
    <li>Lecture 3 comparisons use <code>exercises/lecture3_ate_results.csv</code> produced by the repository’s DoubleML notebook.</li>
    </ul></details></section>`);
  document.getElementById("download-exercise-results").addEventListener("click", () => {
    const link = document.createElement("a");
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type:"application/json"}));
    link.href = url;
    link.download = "almp_lectures_4_5_results.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
}

{
  const report = JSON.parse(document.getElementById("report-data").textContent);
  renderReportSummary(report);
  renderLecture4(report.lecture4);
  renderLecture5(report.lecture5);
}
