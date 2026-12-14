"""Translate configured questions into reusable calls to the lecture estimators."""

from .checkpoints import task_key
from .config import require
from .files import write_json


def propensity_spec(c, method):
    # All non-forest specifications use exactly the same L2 logistic learner.
    return "ridge" if method != "forest" and "ridge" in c.ate.methods else method


def source_keys(q, c):
    """Planning is fit-free: a finaliser can recover a commit made just before interruption."""
    if q.stage == "seco":
        return {"result": task_key("seco", "value" if q.estimand == "allocation" else q.estimand)}
    if q.stage == "simulation":
        parts = dict(result=[q.selection, q.power, q.method])
    elif q.stage == "prediction":
        parts = dict(result=[q.outcome, q.method])
    elif q.stage == "ate":
        parts = {}
        for i, (group, method) in enumerate(c.ate.specifications(q)):
            suffix = str(i) if i else ""
            parts["propensity"+suffix] = ["propensity", group, propensity_spec(c, method)]
            parts["result"+suffix] = ["effect", group, method, q.outcome]
    elif q.stage == "cate":
        parts = dict(core=["core"], result=["post" if q.estimand == "iate_distribution" else "core"])
    else:
        parts = dict(scores=["scores"], result=["contrast", q.rule, q.benchmark])
    return {role: task_key(q.stage, *fields) for role, fields in parts.items()}


class Analysis:
    def __init__(self, c, frame, audit, store):
        self.c, self.frame, self.audit, self.store = c, frame, audit, store
        self.live_forest = None
        self.policy_scores = None

    def question(self, q):
        c, frame, audit, store = self.c, self.frame, self.audit, self.store
        sources = source_keys(q, c)
        if q.stage == "seco":
            from .seco import execute
            execute(c, frame, store, q.estimand)
            return sources

        def task(role, build, deps=()):
            return store.task(sources[role], build, deps)

        if q.stage == "simulation":
            from .simulation import run
            task("result", lambda out: run(c, c.full, None, out, {}, only=(q.selection, q.power, q.method)))
        elif q.stage == "prediction":
            from .prediction import run
            task("result", lambda out: run(
                c, c.full, frame, out, audit, only=(q.outcome, q.method), run_id=store.m["run_id"]))
        elif q.stage == "ate":
            failures = []
            for i, (group, method) in enumerate(c.ate.specifications(q)):
                try:
                    self.effect(sources, str(i) if i else "", group, method, q.outcome)
                except TimeoutError:
                    raise
                except Exception as exc:
                    # A failed component must not suppress independent fits or
                    # turn a partial set of learners into a complete comparison.
                    exc.add_note(f"{group}, {method}, {q.outcome}")
                    failures.append(exc)
            if failures:
                raise ExceptionGroup("Incomplete ATE components: " + ", ".join(map(str, failures)), failures)
        elif q.stage == "cate":
            from exercises.lecture04.solve import fit_core, postprocess
            def fit(out):
                scratch = store.root/"work"/out.name
                scratch.mkdir(parents=True)
                live = fit_core(c, c.full, frame, out, audit, scratch)
                if any(item.estimand == "iate_distribution" for item in c.questions.values()):
                    self.live_forest = live
            core = task("core", fit)
            if q.estimand == "iate_distribution":
                def post(out):
                    require(self.live_forest is not None, "MCF post-analysis needs the original live forest; "
                            "core results are saved. No automatic refit.")
                    postprocess(c, core, self.live_forest, out)
                    self.live_forest = None
                task("result", post, [sources["core"]])
        else:
            self.policy(q, sources)
        return sources

    def effect(self, sources, suffix, group, method, target):
        from .ate import fit_outcome, populations, propensity
        c, store = self.c, self.store
        part = next(part for label, part in populations(self.frame, c) if label == group)
        key = sources["propensity"+suffix]
        cache = store.task(key, lambda out: propensity(c, c.full, group, part, propensity_spec(c, method), out))
        store.task(sources["result"+suffix], lambda out: fit_outcome(
            c, c.full, group, part, method, target, cache, out), [key])

    def policy(self, q, sources):
        from exercises.lecture05.solve import compute_results, fit_scores, load_scores
        c, frame, store = self.c, self.frame, self.store
        components = []

        def component(parts, build):
            key = task_key("policy", "nuisance", *parts)
            parents = [] if parts == ("split",) else [task_key("policy", "nuisance", "split")]
            dest = store.task(key, build, parents)
            components.append(key)
            return dest

        def nuisance(out):
            self.policy_scores = fit_scores(c, c.full, frame, out, checkpoint=component)

        cache = store.task(sources["scores"], nuisance, components)
        deps = [sources["scores"]]
        constrained = {f"supported_{s}_{d}" for s in c.policy.feature_sets for d in c.policy.depths}

        def rule_checkpoint(rule, build):
            key = task_key("policy", "rule", rule)
            parents = [sources["scores"]]
            if rule in constrained:
                parents.append(task_key("policy", "rule", rule.removeprefix("supported_")))
            dest = store.task(key, build, parents)
            deps.append(key)
            return dest

        def compare(out):
            if self.policy_scores is None:
                self.policy_scores = load_scores(c, frame, cache)
            split, y, a, mu, ps, scores = self.policy_scores
            result = compute_results(c, frame, split, y, a, mu, ps, self.audit, c.full, out, scores=scores,
                                     only=(q.rule, q.benchmark), checkpoint=rule_checkpoint)
            write_json(out/"results.json", result)
        store.task(sources["result"], compare, deps)
