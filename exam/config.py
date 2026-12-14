"""Read the exam settings. All column references use stripped, lower-case names."""

from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta, timezone
import math
import ntpath
from pathlib import Path
import re
import tomllib
from typing import get_args, get_origin


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "almp.toml"
EXAM = ROOT / "configs" / "exam.toml"
STAGES = ("simulation", "prediction", "ate", "cate", "policy")

SECO = {
    "q01": ("outcome_audit", "descriptive"),
    "q02": ("sample", "stratified_split"),
    "q03": ("support", "multinomial_boosting"),
    "q04": ("effects", "multi_arm_aipw"),
    "q05": ("heterogeneity", "gate_and_iate"),
    "q06": ("selection", "validation_dr"),
    "q07": ("value", "paired_dr"),
    "q08": ("allocation", "shares_and_subgroups"),
}


@dataclass
class Data:
    input: str
    output: str
    id: str
    adapter: str = "csv"


@dataclass
class Features:
    numeric: list[str]
    categorical: list[str]

    @property
    def controls(self):
        return self.numeric + self.categorical


@dataclass
class Outcome:
    kind: str
    columns: list[str]
    units: str
    codes: list[str] = field(default_factory=list)
    event: str = ""


@dataclass
class Treatment:
    column: str
    actions: dict[str, str]
    control: str
    treated: list[str]
    labels: dict[str, str]

    @property
    def arms(self):
        return [self.control, *self.treated]

    @property
    def comparison(self):
        return " + ".join(self.treated) + " vs " + self.control


@dataclass
class Prediction:
    predictors: list[str]
    extra_categorical: list[str]
    test_share: float
    validation_share: float
    regularization: list[float]
    forest_leaves: list[int]
    thresholds: list[float]
    classification: str = ""
    regression: str = ""
    classifiers: list[str] = field(default_factory=list)
    regressors: list[str] = field(default_factory=list)

    def tasks(self):
        if self.classification:
            yield "classification", self.classification, self.classifiers
        if self.regression:
            yield "regression", self.regression, self.regressors


@dataclass
class Ate:
    outcomes: list[str]
    omit: list[str]
    extra_categorical: list[str]
    methods: list[str]
    ridge_alpha: float
    lasso_alpha: float
    propensity_clip: float
    group_by: str = ""
    groups: dict[str, str] = field(default_factory=dict)
    standardize_target: bool = False

    def specifications(self, question):
        """Each comparison reuses the same tasks as its component ATEs."""
        if question.estimand == "ate_difference":
            return [(group, question.method) for group in question.groups]
        if question.estimand == "ate_sensitivity":
            return [("All", method) for method in self.methods]
        return [(question.population, question.method)]


@dataclass
class Cate:
    outcomes: list[str]
    omit: list[str]
    groups: list[str]
    profile: dict[str, str]
    test_share: float
    min_leaf: int
    min_treated_leaf: int
    min_propensity: float
    individual_se: bool
    cluster_sample: int
    seed: int = 42


@dataclass
class Policy:
    outcome: str
    direction: str
    omit: list[str]
    extra_categorical: list[str]
    feature_sets: dict[str, list[str]]
    subgroups: list[str]
    support_by: str
    nuisance_share: float
    test_share: float
    depths: list[int]
    grid: int
    min_leaf_share: float
    propensity_floor: float
    sensitivity_floors: list[float]
    seed: int = 42


@dataclass
class Mode:
    sample: int
    simulation_n: int
    folds: int
    trees: int
    cate_trees: int
    policy_trees: int


@dataclass
class Assessment:
    name: str
    kind: str
    end_at: str = ""
    finalisation_minutes: int = 8

    def timing(self):
        require(self.name.strip() and self.kind in ("rehearsal", "assessment"), "Name the rehearsal or assessment")
        require(1 <= self.finalisation_minutes < 30, "Reserve 1–29 minutes for finalisation")
        if self.kind == "rehearsal":
            require(not self.end_at, "A rehearsal has no assessment deadline")
            return dict(main_target=None, compute_cutoff=None, results_deadline=None, end_at=None)
        end = datetime.fromisoformat(self.end_at)
        require(end.utcoffset() is not None, "Assessment end_at needs an explicit timezone offset")
        end = end.astimezone(timezone.utc)
        deadline = end - timedelta(minutes=30)
        return dict(main_target=(end-timedelta(hours=1)).isoformat(),
                    compute_cutoff=(deadline-timedelta(minutes=self.finalisation_minutes)).isoformat(),
                    results_deadline=deadline.isoformat(), end_at=end.isoformat())


@dataclass
class Question:
    stage: str
    text: str
    estimand: str
    required: bool
    outcome: str = ""
    method: str = ""
    population: str = "All"
    feature: str = ""
    level: str = ""
    rule: str = ""
    benchmark: str = ""
    selection: int = 5
    power: int = 2
    groups: list[str] = field(default_factory=list)


@dataclass
class Config:
    stages: list[str]
    seed: int
    jobs: int
    data: Data
    features: Features
    outcomes: dict[str, Outcome]
    smoke: Mode
    full: Mode
    treatment: Treatment | None = None
    prediction: Prediction | None = None
    ate: Ate | None = None
    cate: Cate | None = None
    policy: Policy | None = None
    seco: dict | None = None
    assessment: Assessment | None = None
    questions: dict[str, Question] = field(default_factory=dict)

    def controls(self, stage):
        return [c for c in self.features.controls if c not in getattr(self, stage).omit]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def typed(value, annotation):
    args = get_args(annotation)
    if get_origin(annotation) is list:
        return isinstance(value, list) and all(typed(x, args[0]) for x in value)
    if get_origin(annotation) is dict:
        return isinstance(value, dict) and all(typed(k, args[0]) and typed(v, args[1]) for k, v in value.items())
    if annotation is float:
        return type(value) in (float, int) and math.isfinite(value)
    return type(value) is annotation


def section(cls, values):
    require(isinstance(values, dict), f"Expected a [{cls.__name__.lower()}] table")
    try:
        obj = cls(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid {cls.__name__} configuration: {exc}") from exc
    for f in fields(obj):
        require(typed(getattr(obj, f.name), f.type), f"Invalid type for {cls.__name__}.{f.name}: expected {f.type}")
    return obj


def subset(values, allowed, label, empty=False):
    require((empty or values) and len(set(values)) == len(values) and set(values) <= set(allowed),
            f"Invalid or duplicate {label}: {values}. Allowed: {list(allowed)}")


def validate(c):
    subset(c.stages, (*STAGES, "seco"), "stages")
    require(c.jobs >= 1 and 0 <= c.seed < 2**32 - 10, "jobs must be positive; seed must be a valid random seed")
    require(c.data.adapter in ("almp", "csv"), "Supported adapters: almp, csv")
    require(bool(c.data.input.strip() and c.data.output.strip()), "Empty input/output path")
    controls = c.features.controls
    subset(controls, controls, "pre-treatment features", empty=True)
    reserved = {c.data.id}
    columns = set(controls) | reserved
    if c.treatment:
        t = c.treatment
        subset(t.arms, set(t.actions.values()), "treatment arms")
        require(t.treated and set(t.arms) == set(t.labels) == set(t.actions.values()),
                "Partition every mapped action explicitly into control and pooled treated arms; supply all labels")
        require(t.column != c.data.id, "Treatment cannot be the identifier")
        reserved.add(t.column)
    for name, spec in c.outcomes.items():
        require(re.fullmatch(r"[a-z][a-z0-9_]*", name), f"Invalid outcome name: {name}")
        require(spec.kind in ("indicator", "numeric", "count") and spec.units.strip(), f"Invalid outcome: {name}")
        subset(spec.columns, spec.columns, f"{name}.columns")
        require(spec.kind == "count" or len(spec.columns) == 1, f"{name} needs one source column")
        if spec.kind != "numeric":
            subset(spec.codes, spec.codes, f"{name}.codes")
            require(spec.event in spec.codes and len(spec.codes) >= 2, f"{name}: specify event and allowed codes")
        else:
            require(not spec.codes and not spec.event, f"{name}: numeric outcome cannot have event codes")
        require(not set(spec.columns) & {c.data.id, getattr(c.treatment, "column", None)}, "Outcome overlaps ID/treatment")
        reserved.update(spec.columns)
    require(not reserved.intersection(controls), f"ID, treatment or outcome in pre-treatment features: {reserved.intersection(controls)}")
    require(all(s and s == s.strip().lower() for s in columns | reserved), "Use normalized lower-case column references")
    if c.data.adapter == "almp":
        from .data import almp_baseline
        subset(controls, almp_baseline(), "ALMP baseline columns", empty=True)
    for mode in (c.smoke, c.full):
        require(mode.sample >= 0 and mode.simulation_n >= 100 and mode.folds >= 2
                and min(mode.trees, mode.cate_trees, mode.policy_trees) >= 1, "Invalid sample, tree or fold settings")
    for stage in c.stages:
        require(stage == "simulation" or getattr(c, stage) is not None, f"Missing [{stage}] settings")
    p = c.prediction
    if p:
        subset(p.predictors, controls, "predictors")
        subset(p.extra_categorical, set(p.predictors) & set(c.features.numeric), "prediction.extra_categorical", True)
        require(p.classification or p.regression, "Specify a classification or regression outcome")
        subset(p.classifiers, ["dummy", "logistic", "forest", "mlp"], "classifiers", not p.classification)
        subset(p.regressors, ["dummy", "ridge", "forest"], "regressors", not p.regression)
        require(bool(p.classifiers) == bool(p.classification) and bool(p.regressors) == bool(p.regression),
                "Each enabled prediction task needs an outcome and models")
        result_columns = {"split", "task", "prediction", "observed", "probability_positive", *p.classifiers,
                          *p.regressors, *(m+"_p1" for m in p.classifiers)}
        require(c.data.id not in result_columns, "Identifier collides with a prediction output column")
        if p.classification:
            require(p.classification in c.outcomes and c.outcomes[p.classification].kind == "indicator",
                    "Classification requires an indicator outcome")
        if p.regression:
            require(p.regression in c.outcomes and c.outcomes[p.regression].kind in ("numeric", "count"),
                    "Regression requires a numeric/count outcome")
        require(0 < p.test_share < 1 and 0 < p.validation_share < 1, "Invalid prediction split")
        require(p.regularization and min(p.regularization) > 0 and p.forest_leaves and min(p.forest_leaves) >= 1
                and p.thresholds and all(0 < v < 1 for v in p.thresholds), "Invalid prediction tuning grid")
    for stage in ("ate", "cate", "policy"):
        s = getattr(c, stage)
        if not s:
            continue
        require(c.treatment is not None, f"[{stage}] requires [treatment]")
        subset(s.omit, controls, f"{stage}.omit", True)
        used = c.controls(stage)
        require(used, f"No {stage} controls")
        subset([s.outcome] if stage == "policy" else s.outcomes, c.outcomes, f"{stage} outcomes")
        subset(getattr(s, "extra_categorical", []), set(used) & set(c.features.numeric), f"{stage}.extra_categorical", True)
    if a := c.ate:
        subset(a.methods, ["ridge", "ols", "lasso", "elastic_net", "mlp", "mean", "forest"], "ATE methods")
        require(0 < a.propensity_clip < 0.5 and min(a.ridge_alpha, a.lasso_alpha) > 0, "Invalid ATE settings")
        require(bool(a.groups) == bool(a.group_by) and "All" not in a.groups and len(set(a.groups.values())) == len(a.groups)
                and (not a.groups or a.group_by in controls), "Invalid or overlapping ATE groups")
        require(c.data.id not in {"group", "validation_fold"}, "Identifier collides with ATE split columns")
    if f := c.cate:
        subset(f.groups, c.controls("cate"), "MCF subgroups")
        require(set(f.profile.values()) <= set(c.features.numeric) & set(c.controls("cate")), "MCF profiles need numeric controls")
        require(len(set(f.profile.values())) == len(f.profile), "Duplicate MCF profile columns")
        output_names = [c.data.id, "cluster", "split", "supported_prediction", "n", "features", *f.outcomes, *f.profile.values()]
        if f.individual_se:
            output_names.extend(t+s for t in f.outcomes for s in ("_se", "_lo", "_hi"))
        require(len(output_names) == len(set(output_names)), "MCF outcome, profile or identifier collides with output names")
        require(0 < f.test_share < 1 and 0 < f.min_propensity < .5 and f.min_leaf >= 2 * f.min_treated_leaf >= 2
                and f.cluster_sample > 100 and 0 <= f.seed < 2**32, "Invalid forest settings (MCF cluster_sample must exceed 100)")
    if p := c.policy:
        require(p.direction in ("maximize", "minimize"), "Policy direction must be maximize or minimize")
        require(p.feature_sets and all(re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in p.feature_sets), "Invalid policy feature sets")
        for k, variables in p.feature_sets.items():
            subset(variables, controls, k)
        subset(p.subgroups, controls, "policy.subgroups", True)
        require(p.support_by in controls, "support_by must name a pre-treatment feature")
        require(0 < p.nuisance_share < 1 and 0 < p.test_share < 1 - p.nuisance_share, "Invalid three-way policy split")
        subset(p.depths, [1, 2, 3], "policy depths")
        policy_ids = [f"{k}_{d}" for k in p.feature_sets for d in p.depths]
        reserved_names = [c.data.id, "split", "observed", *c.treatment.arms, *policy_ids, *["supported_"+s for s in policy_ids]]
        require(len(reserved_names) == len(set(reserved_names)), "Policy/action names collide with each other or output columns")
        score_names = {prefix+arm for arm in c.treatment.arms for prefix in ("score_", "p_", "mu_")}
        require(c.data.id not in {"observed_action", "observed_outcome", *score_names}
                and not {f"dr_score_{i}" for i in range(len(c.treatment.arms))} & set([c.data.id, *controls]),
                "Policy score column name collision")
        require(p.grid >= 5 and 0 < p.min_leaf_share <= 1 / 2**max(p.depths)
                and all(0 < v < 1 for v in [p.propensity_floor, *p.sensitivity_floors])
                and 0 <= p.seed < 2**32 - len(c.treatment.arms) - 1, "Invalid policy settings (MCF grid must be at least 5)")
    if "seco" in c.stages:
        s = c.seco
        require(c.stages == ["seco"] and c.assessment and c.data.adapter == "almp" and
                c.data.id == "pers" and c.treatment and c.treatment.column == "ptype" and
                c.treatment.arms == ["none", "T1", "T2", "E1", "E2"] and
                c.treatment.actions == dict(zip(map(str, range(5)), c.treatment.arms)),
                "Expected the five separate SECO actions in PTYPE order")
        require(isinstance(s, dict) and list(c.questions) == list(SECO) and
                all(q.required for q in c.questions.values()), "Expected SECO steps q01 through q08")
        require(0 < s["test_share"] < 1 and 0 < s["validation_share"] < 1
                and 0 < s["propensity_floor"] < s["sensitivity_floor"] < .2
                and s["tree_features"] == ["voc_deg", "unem_x0", "earn_x0"]
                and s["groups"] == ["voc_deg", "age", "unem_x0"]
                and set(s["groups"] + s["tree_features"]) <= set(controls)
                and s["depths"] == [2, 3] and 0 < s["min_leaf_share"] <= .125 and s["grid"] >= 5
                and s["age_cut"] == 40 and s["unemployment_cut"] == 12
                and s["contrasts"] == [[1,0], [2,0], [3,0], [4,0], [2,1], [4,3]],
                "Invalid SECO settings")
        require(set(c.outcomes) == {f"{v}{y}" for v in ("employment","earnings") for y in (3,6,9)},
                "Expected all six SECO outcomes")
        for y in (3, 6, 9):
            emp, earn = c.outcomes[f"employment{y}"], c.outcomes[f"earnings{y}"]
            require(emp.kind == "indicator" and emp.event == "1" and emp.codes == ["1","2","3"]
                    and emp.columns == [f"emplx{y}_4"] and earn.kind == "numeric"
                    and earn.columns == [f"earnx{y}_4"], "Incorrect ALMP outcome mapping")
    if c.assessment is not None:
        validate_assignment(c)
    else:
        require(not c.questions, "Questions require [assessment] settings")
    return c


def validate_assignment(c):
    c.assessment.timing()
    require(c.full.sample == 0, "Assessment mode requires full.sample = 0 (all eligible input rows)")
    require(c.questions and any(q.required for q in c.questions.values()), "Select at least one required question")
    require({q.stage for q in c.questions.values()} == set(c.stages),
            "stages must match the stages selected by questions")
    supported = {"simulation": ["simulation_effect"], "prediction": ["test_performance"],
                 "ate": ["pooled_binary_ate", "ate_difference", "ate_sensitivity"],
                 "cate": ["pooled_binary_ate", "pooled_binary_gate", "iate_distribution"], "policy": ["paired_policy_gain"]}
    for key, q in c.questions.items():
        require(re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key) and not ntpath.isreserved(key) and q.text.strip(),
                f"Invalid question ID or text: {key}")
        if q.stage == "seco":
            require((q.estimand, q.method) == SECO[key] and q.population == "All" and
                    not (q.groups or q.feature or q.level) and
                    q.outcome == ("employment9" if key >= "q04" else "") and
                    (q.rule, q.benchmark) == (("validation_winner", "observed") if key >= "q06" else ("", "")),
                    f"{key}: unsupported SECO selectors")
            continue
        require(q.estimand in supported[q.stage], f"{key}: unsupported estimand for {q.stage}; choose {supported[q.stage]}")
        if q.stage == "simulation":
            require(not q.outcome and q.selection in (0, 5) and q.power in (1, 2) and q.method in ("linear", "quadratic"),
                    f"{key}: select an implemented simulation design and model")
        else:
            require(q.selection == 5 and q.power == 2, f"{key}: DGP parameters only apply to simulation")
        if q.stage == "prediction":
            require(any(q.outcome == t and q.method in models for _, t, models in c.prediction.tasks()),
                    f"{key}: prediction outcome/model not configured")
        require(not q.groups or q.estimand == "ate_difference", f"{key}: groups only apply to an ATE difference")
        if q.stage == "ate":
            require(q.outcome in c.ate.outcomes and q.method in c.ate.methods and q.population in ["All", *c.ate.groups],
                    f"{key}: invalid IRM outcome, method or population")
            if q.estimand == "ate_difference":
                subset(q.groups, c.ate.groups, f"{key} contrast groups")
                require(len(q.groups) == 2 and q.population == "All", f"{key}: select two disjoint groups")
            if q.estimand == "ate_sensitivity":
                require(q.population == "All" and len(c.ate.methods) >= 2,
                        f"{key}: compare at least two methods for the full population")
        if q.stage == "cate":
            require(q.outcome in c.cate.outcomes, f"{key}: unknown forest outcome")
            require((q.feature in c.cate.groups and bool(q.level)) if q.estimand == "pooled_binary_gate"
                    else not (q.feature or q.level), f"{key}: select an explicit configured GATE feature and level")
        if q.stage == "policy":
            rules = [f"{s}_{d}" for s in c.policy.feature_sets for d in c.policy.depths]
            require(q.outcome == c.policy.outcome and q.rule in rules + ["supported_"+s for s in rules]
                    and q.benchmark in c.treatment.arms, f"{key}: select a policy tree, outcome and fixed comparison arm")
        require(q.stage == "ate" or q.population == "All", f"{key}: unsupported population restriction")
        require(q.stage in ("prediction", "ate", "simulation") or not q.method, f"{key}: unsupported method override")
        require(q.stage == "policy" or not (q.rule or q.benchmark), f"{key}: rule/benchmark only applies to policy")
        require(q.stage == "cate" or not (q.feature or q.level), f"{key}: subgroup level only applies to GATEs")


def load_config(path=DEFAULT):
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    return parse_config(raw, path.parent)


def parse_config(raw, base):
    raw = dict(raw)
    if "assessment" in raw and not raw.get("stages") and not raw.get("questions"):
        raise ValueError("No assignment configured. Fill configs/exam.toml from the current assignment "
                         "and set the session end time before launching.")
    for key, cls in (("data", Data), ("features", Features), ("treatment", Treatment), ("prediction", Prediction),
                     ("ate", Ate), ("cate", Cate), ("policy", Policy), ("smoke", Mode), ("full", Mode),
                     ("assessment", Assessment)):
        if raw.get(key) is not None:
            raw[key] = section(cls, raw[key])
    if not isinstance(raw.get("outcomes"), dict):
        raise ValueError("Expected [outcomes] definitions")
    raw["outcomes"] = {k: section(Outcome, v) for k, v in raw["outcomes"].items()}
    require(isinstance(raw.get("questions", {}), dict), "Expected [questions.<id>] definitions")
    raw["questions"] = {k: section(Question, v) for k, v in raw.get("questions", {}).items()}
    try:
        c = Config(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid configuration: {exc}") from exc
    require(typed(c.stages, list[str]) and typed(c.jobs, int) and typed(c.seed, int), "Invalid stages, jobs or seed")
    validate(c)
    for key in ("input", "output"):
        setattr(c.data, key, str((base / getattr(c.data, key)).resolve()))
    return c
