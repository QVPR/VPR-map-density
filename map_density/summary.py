"""
Results pooled over the pairs of targets, VPR methods and datasets (Table I, Figure 3): for every model, whether each
pair of targets is met (evaluation.met_targets) and the map size, the stored references relative to the full map (Ref1 at
k=1).
"""
import numpy as np

from map_density.config import DATASETS, METHOD_LABELS
from map_density.evaluation import SELECTOR_MODELS, fixed_rar, load_evaluation, met_targets

# Table I: models at the map size of our constant selector, then those with a fixed map size
SAME_COUNT = (("constant_lookup", "Constant (ours)"), ("variable_lookup_matched", "Variable (ours)"),
              ("flow_constant", "Network flow"))
FIXED_COUNT = (("fixed_k1", "Full map (k = 1)"), ("bsf", "BSF (2x refs)"))


def load_cases(experiment, targets="high", baselines=True):
    """
    {model: (met (T, R) bool, map size relative to k=1 (T, R))} of one experiment. Models: SELECTOR_MODELS, fixed_k<k> for
    every globally fixed factor, and with baselines flow_constant, flow_variable and bsf.
    """
    evaluation = load_evaluation(experiment, targets)
    achievable = evaluation["achievable_rar"]
    full_refs = float(evaluation["fixed_refs"][list(evaluation["fixed_factors"]).index(1)])

    def case(achieved, refs):
        return met_targets(achieved, evaluation["targets_rar"], achievable), np.broadcast_to(refs / full_refs, achieved.shape)

    cases = {model: case(evaluation[f"{model}_rar"], evaluation[f"{model}_refs"]) for model in SELECTOR_MODELS}
    for k, refs in zip(evaluation["fixed_factors"], evaluation["fixed_refs"]):
        cases[f"fixed_k{k}"] = case(fixed_rar(evaluation, int(k)), float(refs))
    if baselines:
        with np.load(experiment.baselines_file) as b:
            for name in ("flow_constant", "flow_variable"):
                cases[name] = case(b[f"{name}_rar"], b[f"{name}_refs"])
            cases["bsf"] = case(b["bsf_rar"], float(b["bsf_refs"]))
    return cases


def pool(cases_list):
    """Cases of several experiments, flattened and concatenated per model (the models they all have)."""
    models = set.intersection(*(set(c) for c in cases_list))
    return {m: tuple(np.concatenate([np.ravel(c[m][i]) for c in cases_list]) for i in (0, 1)) for m in models}


def success_and_ratio(pooled, model):
    """(success rate in %, mean map size relative to k=1) of a model over pooled cases."""
    met, ratio = pooled[model]
    return 100 * float(np.mean(met)), float(np.mean(ratio))


def table_rows(cases):
    """
    Rows of Table I: (dataset label, row label, pooled cases) per VPR method, per dataset ("All") and over both
    datasets. cases: {(dataset, method): load_cases output}.
    """
    rows = []
    for dataset in DATASETS:
        keys = [key for key in cases if key[0] == dataset]
        if not keys:
            continue
        rows += [(DATASETS[dataset]["label"], METHOD_LABELS[method], pool([cases[dataset, method]]))
                 for _, method in keys]
        rows.append((DATASETS[dataset]["label"], "All", pool([cases[key] for key in keys])))
    if len({dataset for dataset, _ in cases}) > 1:
        rows.append(("Both datasets", "", pool(list(cases.values()))))
    return rows


def _row_cells(pooled):
    """Map size (%) of the constant selector, and per model of SAME_COUNT + FIXED_COUNT (met, total) or None."""
    refs = 100 * float(np.mean(pooled["constant_lookup"][1]))
    met = {m: (int(pooled[m][0].sum()), pooled[m][0].size) if m in pooled else None for m, _ in SAME_COUNT + FIXED_COUNT}
    best = max(v[0] for m, _ in SAME_COUNT if (v := met[m]) is not None)
    return refs, met, best


def table_text(cases, title="Table I"):
    """Table I as plain text. '*': most pairs met at the same map size."""
    rows = table_rows(cases)
    header = ["Dataset", "VPR method", "Map size (%)"] + [label for _, label in SAME_COUNT] + [""] + \
             [label for _, label in FIXED_COUNT]
    body = []
    previous = None
    for dataset, label, pooled in rows:
        refs, met, best = _row_cells(pooled)

        def cell(m, mark):
            if met[m] is None:
                return "--"
            text = f"{met[m][0]}/{met[m][1]}"
            return text + ("*" if mark and met[m][0] == best else " ")
        body.append([dataset if dataset != previous else "", label, f"{refs:.1f}"] +
                    [cell(m, True) for m, _ in SAME_COUNT] + ["|"] + [cell(m, False) for m, _ in FIXED_COUNT])
        previous = dataset
    widths = [max(len(r[c]) for r in [header] + body) for c in range(len(header))]

    def line(r):
        return "  ".join(v.ljust(w) if c < 2 else v.rjust(w) for c, (v, w) in enumerate(zip(r, widths))).rstrip()
    group = " " * (sum(widths[:3]) + 6) + "Same map size".center(sum(widths[3:6]) + 4) + "    " + \
        "Fixed map size, more storage"
    rule = "-" * len(line(header))
    lines = [title, "", group, line(header), rule]
    for r, (dataset, label, _) in zip(body, rows):
        if (label == "All" or dataset == "Both datasets") and lines[-1] != rule:
            lines.append(rule)
        lines.append(line(r))
        if label == "All":
            lines.append(rule)
    lines += [rule if lines[-1] != rule else None, "",
              "Success rate: target pairs met, out of the pairs in the row. A pair (target Local Recall@1, target RAR) is met",
              "when the RAR on the unseen query reaches the target RAR or, if no constant density reaches it at any",
              "candidate k, the best RAR over the constant densities (tolerance 0.005).",
              "Map size: mean stored references in % of the full map (k = 1). Our variable selector and network flow are",
              "given the map size chosen by our constant selector. BSF stores both Ref1 and Ref2 at k = 1.",
              "*: most pairs met at the same map size."]
    return "\n".join(line for line in lines if line is not None) + "\n"
