"""Is a gap the model or the cutoff? Cutoffs chosen on validation, calibration, and the final-model rule.

    python -m ror.evalx genimage_val     validation scores for every model (run first)
    python -m ror.calibrate rule         write the final-model selection rule down (before U4 is tested)
    python -m ror.calibrate fit          cutoffs, test results under each, paired comparisons, final model

Everything is fitted on the SD v1.4 validation images (the 10% no model trained on); no test image is used.
  t_clean   the cutoff with the best balanced accuracy on clean validation images
  t_shared  the same on validation images damaged by sharing (half size, JPEG 75)
  Platt     a logistic regression on the model's logit, fitted on clean validation images
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from ror import preds, zoo
from ror.collect import final_models
from ror.config import GENERATORS, RESULTS, SEEDS, TRAIN_GENERATOR
from ror.metrics import score
from ror.preds import GENIMAGE_PROTOCOLS

N_BOOTSTRAP = 1000
N_BINS = 15
TIE = 0.3  # models within this many validation points: take the one with fewer trainable parameters
CONDITIONS = [("genimage", p) for p in GENIMAGE_PROTOCOLS] + [("matched", "matched")]
SUMMARY = RESULTS / "final_summary.md"
RULE_TITLE = "## Final-model selection rule (fixed before any U4 test result)"
RULE = f"""{RULE_TITLE}

The final model is the one with the highest mean of validation accuracy on clean images (`resize`) and on
fixed-damage images (`val_u2v2`), each at the model's own clean-validation cutoff, averaged over 3 seeds.
If two models are within {TIE} points, the one with fewer trainable parameters is chosen.
Test results play no part in the choice.
"""


def rule():
    text = SUMMARY.read_text() if SUMMARY.exists() else "# Final results summary\n"
    if RULE_TITLE not in text:
        SUMMARY.write_text(text.rstrip() + "\n\n" + RULE)
    print(RULE)


def best_cutoff(labels, p):
    """Cutoff with the best balanced accuracy; the middle one when several are equal."""
    values = np.unique(p)
    cutoffs = np.concatenate([[values[0] / 2], (values[1:] + values[:-1]) / 2, [(1 + values[-1]) / 2]])
    fakes, reals = np.sort(p[labels == 1]), np.sort(p[labels == 0])
    caught = 1 - np.searchsorted(fakes, cutoffs, side="right") / len(fakes)
    passed = np.searchsorted(reals, cutoffs, side="right") / len(reals)
    balanced = (caught + passed) / 2
    plateau = cutoffs[balanced >= balanced.max() - 1e-12]
    return float(plateau[len(plateau) // 2])


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def ece(labels, p):
    """Expected calibration error of P(AI), 15 equal-width bins."""
    bins = np.clip((p * N_BINS).astype(int), 0, N_BINS - 1)
    total = 0.0
    for b in range(N_BINS):
        inside = bins == b
        if inside.any():
            total += inside.mean() * abs(labels[inside].mean() - p[inside].mean())
    return total * 100


def fit_one(code, seed):
    clean = preds.load(code, "genimage_val", "resize", seed)[TRAIN_GENERATOR]
    shared = preds.load(code, "genimage_val", "shared", seed)[TRAIN_GENERATOR]
    damaged = preds.load(code, "genimage_val", "val_u2v2", seed)[TRAIN_GENERATOR]
    platt = LogisticRegression(C=1e6).fit(logit(clean["p"])[:, None], clean["label"])
    t_clean = best_cutoff(clean["label"], clean["p"])
    return {
        "t_clean": t_clean,
        "t_shared": best_cutoff(shared["label"], shared["p"]),
        "platt_slope": float(platt.coef_[0, 0]),
        "platt_intercept": float(platt.intercept_[0]),
        "val_clean_acc": ((clean["p"] > t_clean) == clean["label"]).mean() * 100,
        "val_damaged_acc": ((damaged["p"] > t_clean) == damaged["label"]).mean() * 100,
    }


def rule_accuracy(code, testset, protocol, cutoffs):
    """{generator: per-image correctness [images], averaged over seeds} at each seed's own cutoff."""
    out = {}
    for seed in SEEDS:
        for g, d in preds.load(code, testset, protocol, seed).items():
            out.setdefault(g, []).append((d["p"] > cutoffs[seed]) == d["label"])
    return {g: np.mean(v, axis=0) for g, v in out.items()}


def paired_ci(reference, other, rng):
    """Mean over generators of the accuracy difference, with a bootstrap 95% CI over images within each generator."""
    boots, points = [], []
    for g in GENERATORS:
        diff = other[g] - reference[g]
        points.append(diff.mean())
        idx = rng.integers(0, len(diff), (N_BOOTSTRAP, len(diff)))
        boots.append(diff[idx].mean(1))
    lo, hi = np.percentile(np.mean(boots, axis=0) * 100, [2.5, 97.5])
    return np.mean(points) * 100, lo, hi


def trainable_parameters(code):
    """Counted from the saved weights: adapters, heads, noise branch and gate. Buffers are not trained."""
    n_lora = 0
    run = zoo.backbone(code)
    if run:
        saved = torch.load(zoo.checkpoint(run, 0), map_location="cpu", weights_only=False)
        n_lora = sum(v.numel() for layer in saved["lora"] for v in layer.values())
    return n_lora + sum(p.numel() for p in zoo.Scorer(code, 0).model.parameters())


def fit():
    models = {name: code for name, (code, _) in final_models().items()}
    models = {n: c for n, c in models.items() if all(preds.has(c, "genimage_val", v) for v in ("resize", "shared", "val_u2v2"))}
    cutoff_rows, fitted = [], {}
    for name, code in models.items():
        for seed in SEEDS:
            fitted[code, seed] = fit_one(code, seed)
            cutoff_rows.append({"model": name, "code": code, "seed": seed} | fitted[code, seed])
    cutoffs = pd.DataFrame(cutoff_rows)
    cutoffs.to_csv(RESULTS / "calibration_cutoffs.csv", index=False)

    rows = []
    for name, code in models.items():
        for testset, protocol in CONDITIONS:
            if not preds.has(code, testset, protocol):
                continue
            for seed in SEEDS:
                f = fitted[code, seed]
                for g, d in preds.load(code, testset, protocol, seed).items():
                    scaled = 1 / (1 + np.exp(-(f["platt_slope"] * logit(d["p"]) + f["platt_intercept"])))
                    for rule_name, t in [("0.5", 0.5), ("t_clean", f["t_clean"]), ("t_shared", f["t_shared"])]:
                        rows.append(
                            {"model": name, "code": code, "seed": seed, "generator": g, "protocol": protocol, "rule": rule_name}
                            | score(d["label"], d["p"], t)
                            | {"ece": ece(d["label"], d["p"]), "ece_platt": ece(d["label"], scaled)}
                        )
    test = pd.DataFrame(rows)
    test.to_csv(RESULTS / "calibration_test.csv", index=False)

    rng, compare = np.random.default_rng(0), []
    reference = "retrained_sd14"
    for testset, protocol in CONDITIONS:
        if not preds.has(reference, testset, protocol):
            continue
        for rule_name in ["0.5", "t_clean", "t_shared"]:
            pick = lambda c: {s: 0.5 if rule_name == "0.5" else fitted[c, s][rule_name] for s in SEEDS}  # noqa: E731
            base = rule_accuracy(reference, testset, protocol, pick(reference))
            for name, code in models.items():
                if code == reference or not preds.has(code, testset, protocol):
                    continue
                diff, lo, hi = paired_ci(base, rule_accuracy(code, testset, protocol, pick(code)), rng)
                compare.append({"model": name, "protocol": protocol, "rule": rule_name, "acc_diff": diff, "lo": lo, "hi": hi})
    compare = pd.DataFrame(compare)
    compare.to_csv(RESULTS / "calibration_compare.csv", index=False)
    selection = select(models, cutoffs)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(cutoffs.groupby("model", sort=False)[["t_clean", "t_shared", "val_clean_acc", "val_damaged_acc"]].mean().round(3).to_string())
    print("\nMean over generators and seeds:")
    print(test[test.protocol.isin(["resize", "shared", "matched"])].groupby(["protocol", "model", "rule"], sort=False)[
        ["acc", "bal_acc", "real_acc", "fake_acc", "auc", "tpr_at_5fpr", "ece", "ece_platt"]].mean().round(2).to_string())
    print("\nMinus Frozen CLIP under the same cutoff rule (accuracy points, 95% CI):")
    print(compare[compare.protocol.isin(["resize", "shared", "matched"])].round(2).to_string(index=False))
    print("\nFinal-model selection (validation only):")
    print(selection.round(2).to_string(index=False))


def select(models, cutoffs):
    score_ = cutoffs.assign(score=(cutoffs.val_clean_acc + cutoffs.val_damaged_acc) / 2).groupby("code")["score"].mean()
    table = pd.DataFrame([{"model": n, "code": c, "val_score": score_[c], "trainable_parameters": trainable_parameters(c)}
                          for n, c in models.items()]).sort_values("val_score", ascending=False)
    close = table[table.val_score >= table.val_score.max() - TIE]
    chosen = close.loc[close.trainable_parameters.idxmin(), "code"]
    table["selected"] = table.code == chosen
    table.to_csv(RESULTS / "final_selection.csv", index=False)
    (RESULTS / "final_model.json").write_text(json.dumps({"code": chosen}))
    return table


if __name__ == "__main__":
    {"rule": rule, "fit": fit}[sys.argv[1]]()
