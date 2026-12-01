"""Every final result table, from saved predictions only (CPU).

    python -m ror.final_analysis

Writes to results/: final_metrics.csv (per seed, generator and condition), final_table.csv (the main table),
final_significance.csv (every model minus Frozen CLIP, paired), analysis_factorial.csv (main effects and
two-way interactions of LoRA, Sharing Aug and Noise over the 8 combinations), final_ablation.csv (the U4 chain,
each step against the previous one), final_gates.csv (mean gate per condition).
"""
import numpy as np
import pandas as pd

from ror import preds
from ror.analysis import N_BOOTSTRAP, auc, compare
from ror.calibrate import CONDITIONS
from ror.collect import final_models
from ror.config import GENERATORS, RESULTS, SEEDS
from ror.metrics import score

REFERENCE = "retrained_sd14"
FACTORS = ["LoRA", "Sharing Aug", "Noise"]
ABLATION = ["u2u3", "u4a1", "u4a2", "u4f"]


def available(code, testset, protocol):
    return preds.has(code, testset, protocol)


def metrics(models):
    rows, gates = [], []
    for name, (code, _) in models.items():
        for testset, protocol in CONDITIONS:
            if not available(code, testset, protocol):
                continue
            for seed in SEEDS:
                for g, d in preds.load(code, testset, protocol, seed).items():
                    key = {"model": name, "code": code, "seed": seed, "generator": g, "protocol": protocol}
                    rows.append(key | score(d["label"], d["p"]))
                    if "gate" in d and not np.allclose(d["gate"], 1):
                        gates.append(key | {"mean_gate": float(d["gate"].mean())})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "final_metrics.csv", index=False)
    pd.DataFrame(gates).to_csv(RESULTS / "final_gates.csv", index=False)
    per_seed = table.groupby(["protocol", "model", "seed"], sort=False)[["acc", "real_acc", "fake_acc", "auc"]].mean()
    main = per_seed.groupby(["protocol", "model"], sort=False).agg(
        {"acc": ["mean", "std"], "real_acc": "mean", "fake_acc": "mean", "auc": ["mean", "std"]})
    main.to_csv(RESULTS / "final_table.csv")
    print(main.round(2).to_string())
    if gates:
        print("\nMean gate per condition:")
        print(pd.DataFrame(gates).pivot_table(index="model", columns="protocol", values="mean_gate", sort=False).round(3).to_string())


def significance(models):
    rng, rows = np.random.default_rng(0), []
    for testset, protocol in CONDITIONS:
        if not available(REFERENCE, testset, protocol):
            continue
        reference = preds.load_seeds(REFERENCE, testset, protocol)
        for name, (code, _) in models.items():
            if code == REFERENCE or not available(code, testset, protocol):
                continue
            for row in compare(reference, preds.load_seeds(code, testset, protocol), rng):
                rows.append({"model": name, "protocol": protocol} | row)
        print(f"significance: {protocol} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "final_significance.csv", index=False)
    show = table[(table.generators == "all 8") & table.protocol.isin(["resize", "shared", "matched"])]
    print(show[["model", "protocol", "acc_diff", "acc_diff_lo", "acc_diff_hi", "auc_diff", "auc_diff_lo", "auc_diff_hi", "mcnemar_p"]]
          .round(3).to_string(index=False))


def ablation(models):
    """Each U4 part against the model before it, on the same images."""
    rng, rows = np.random.default_rng(0), []
    by_variant = {}
    for code, factors in models.values():
        base = code.rsplit("_", 1)[0] if code.endswith(("_concat", "_gate")) else code
        by_variant[base] = code
    chain = [v for v in ABLATION if v in by_variant]
    for testset, protocol in CONDITIONS:
        for before, after in zip(chain, chain[1:]):
            a, b = by_variant[before], by_variant[after]
            if a == b or not (available(a, testset, protocol) and available(b, testset, protocol)):
                continue
            row = compare(preds.load_seeds(a, testset, protocol), preds.load_seeds(b, testset, protocol), rng)[0]
            rows.append({"step": f"{before} -> {after}", "protocol": protocol} | row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "final_ablation.csv", index=False)
    if len(table):
        print(table[["step", "protocol", "acc_diff", "acc_diff_lo", "acc_diff_hi", "auc_diff", "auc_diff_lo", "auc_diff_hi"]]
              .round(2).to_string(index=False))


def contrasts():
    """Weights over the 8 cells for each main effect and two-way interaction."""
    cells = [(l, a, n) for l in (0, 1) for a in (0, 1) for n in (0, 1)]
    signs = np.array([[1 if c[i] else -1 for c in cells] for i in range(3)])
    out = {name: signs[i] / 4 for i, name in enumerate(FACTORS)}
    # interaction = (effect of one factor with the other on) - (with it off), each a mean over 2 pairs of cells
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        out[f"{FACTORS[i]} x {FACTORS[j]}"] = signs[i] * signs[j] / 2
    return cells, out


def factorial(models):
    cells, weights = contrasts()
    by_cell = {(f[0], f[1], int(f[2] == "noise")): code for code, f in models.values() if f[2] != "robust"}
    missing = [c for c in cells if c not in by_cell]
    if missing:
        print(f"effects table skipped: {len(missing)} of the 8 combinations are not trained yet")
        return
    names, w = list(weights), np.array(list(weights.values()))  # [effects, 8]
    rng, rows = np.random.default_rng(0), []
    for testset, protocol in CONDITIONS:
        if not all(available(by_cell[c], testset, protocol) for c in cells):
            print(f"effects table: {protocol} not scored for all 8 models yet")
            continue
        loaded = [preds.load_seeds(by_cell[c], testset, protocol) for c in cells]
        points, boots = [], []
        for g in GENERATORS:
            rows_, y, _ = loaded[0][g]
            for d in loaded[1:]:
                assert (d[g][0] == rows_).all(), "models were tested on different images"
            p = np.stack([d[g][2].mean(0) for d in loaded])  # seed-averaged P(AI), [8, images]
            points.append(_effects(y, p, w))
            boots.append([_effects(y[i], p[:, i], w) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOTSTRAP))])
        point, boot = np.mean(points, 0), np.mean(boots, 0)  # [2, effects], [1000, 2, effects]
        for m, metric in enumerate(["acc", "auc"]):
            for e, name in enumerate(names):
                lo, hi = np.percentile(boot[:, m, e], [2.5, 97.5])
                rows.append({"protocol": protocol, "effect": name, "metric": metric, "estimate": point[m, e], "lo": lo, "hi": hi,
                             "ci_excludes_0": bool(lo > 0 or hi < 0)})
        print(f"effects table: {protocol} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "analysis_factorial.csv", index=False)
    print(table.round(2).to_string(index=False))


def _effects(y, p, w):
    """[accuracy effects, AUC effects] in percentage points."""
    cells = np.array([((p > 0.5) == y).mean(1), [auc(y, row) for row in p]])  # [2, 8]
    return cells @ w.T * 100


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    models = final_models()
    print(f"{len(models)} models: " + ", ".join(models))
    metrics(models)
    factorial(models)
    ablation(models)
    significance(models)


if __name__ == "__main__":
    main()
