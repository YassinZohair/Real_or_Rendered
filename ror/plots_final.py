"""Phase 8: every result figure, table and quoted number of the final delivery, from saved files only (CPU, no torch).

    python -m ror.plots final                      build every figure, numbers.json/.md, the manifest and the summary
    python -m ror.plots final --only F03 F07       build some figures (numbers, manifest and summary are rebuilt too)
    python -m ror.plots check                      the checks that must pass before the experiments freeze
    python -m ror.plots export_web DIR             copy the slide PNGs into the website's resources folder

Reads results/ (CSV files and the per-image predictions in results/preds/) and writes results/figures/final/:
    slides/<file>.png (+ .svg)   16:9, 200 dpi, projector font sizes
    poster/<file>.png            300 dpi, poster font sizes
    data/<id>.csv                exactly the values each figure draws
    numbers.json, numbers.md     every number quoted in slide, poster and website text
    manifest.csv                 one row per figure: files, inputs (time, size), git commit, build time, models
and adds the claim-by-claim verdicts to results/final_summary.md.

Analysis stays in the phase modules; this module only reads their outputs. The exceptions are summaries that
need predictions from two models at once (per-condition accuracy at each model's own validation cutoff, the
paired differences the claims need), computed here from the saved predictions with the cutoffs fitted on
validation by ror.calibrate.
"""
import argparse
import json
import re
import shutil
import subprocess
import textwrap
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

from ror import collect
from ror.config import DAMAGED_PER_CLASS, GENERATORS, JPEG_QUALITIES, RESULTS, SEEDS, SHARED_QUALITY, SHARED_SCALE, \
    TEST_PER_CLASS, TRAIN_GENERATOR
from ror.plots import AXIS, GRID, MUTED, NAMES, SURFACE, TEXT

OUT = RESULTS / "figures" / "final"
PREDS = RESULTS / "preds"
REPO = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------------------------------------------
# Style constants (the only number literals allowed in this module besides these: see `check`)
# ---------------------------------------------------------------------------------------------------------------
STYLES = {
    "slide": {"width": 13.33, "dpi": 200, "font": 15},
    "poster": {"width": 10.0, "dpi": 300, "font": 11},
}
ASPECT = 9 / 16
# One colour per set of updates, the same in every figure. The backbone (Frozen or LoRA CLIP) is shown by
# hatching, marker shape and line style, so 12 models need only 6 hues. These are the reference palette's
# first six slots in their validated order (CVD separation >= 9, normal vision >= 19.6; see plots_m2).
UPDATE_COLORS = {
    "none": "#2a78d6",
    "aug": "#eb6834",
    "noise": "#1baf7a",
    "aug_noise": "#eda100",
    "format_matched": "#e87ba4",
    "robust_noise": "#008300",
}
UPDATE_NAMES = {
    "none": "no update",
    "aug": "+ Sharing Aug",
    "noise": "+ Noise",
    "aug_noise": "+ Sharing Aug + Noise",
    "format_matched": "+ Sharing Aug + Noise, format-matched (A1)",
    "robust_noise": "+ Sharing Aug + Robust Noise (U4)",
}
BACKBONE_STYLE = {"Frozen": {"hatch": None, "marker": "o", "line": "-"},
                  "LoRA": {"hatch": "///", "marker": "s", "line": "--"}}
# Test conditions are not models, so they wear greys and marker shapes, never hues.
CONDITION_GREYS = {"resize": "#3a3936", "shared": "#a9a79f", "matched": "#52514e"}
CONDITION_MARKERS = {"resize": "o", "shared": "^", "matched": "s"}
RULE_GREYS = {"0.5": "#c3c2b7", "t_clean": "#3a3936", "t_shared": "#8a8880"}
RULE_MARKERS = {"0.5": "o", "t_clean": "D", "t_shared": "^"}
REAL_GREY, AI_GREY = "#a9a79f", "#3a3936"
HEAT = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", "#9cc3ef", "#2a78d6", "#0d3f80"])
CHANCE = 50
TIE_FILL = "#eeede8"
HEADER_PAD = 0.12  # inches above the title and below the subtitle
DARK_CELL = 0.6  # heatmap cells darker than this share of the range get white text

CONDITIONS = (
    [("genimage", "resize", "Clean")]
    + [("genimage", f"jpeg{q}", f"JPEG {q}") for q in JPEG_QUALITIES]
    + [("genimage", "shared", "Shared"), ("matched", "matched", "Format-\nmatched")]
)
DAMAGE = [c for c in CONDITIONS if c[0] == "genimage"]
LABEL = {p: label.replace("-\n", "-").replace("\n", " ") for _, p, label in CONDITIONS}
SHARED_TEXT = f"half size, JPEG {SHARED_QUALITY}"


# ---------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    variant: str
    code: str
    display: str
    short: str
    backbone: str  # "Frozen" or "LoRA"
    updates: str  # key of UPDATE_COLORS
    final: bool = False

    @property
    def color(self):
        return UPDATE_COLORS[self.updates]

    @property
    def key(self):
        return slug(self.display)

    @property
    def label(self):
        return self.short + ("  (final)" if self.final else "")


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _updates(variant, factors):
    if variant in ("u4a1", "u4a2"):
        return "format_matched"
    _, aug, noise = factors
    if noise == "robust":
        return "robust_noise"
    return {(0, "none"): "none", (1, "none"): "aug", (0, "noise"): "noise", (1, "noise"): "aug_noise"}[aug, noise]


def lambda_choice():
    return json.loads((RESULTS / "u4_lambda.json").read_text())


@lru_cache(maxsize=None)
def dropped():
    """Trained models left out of the figures, with the reason (kept in numbers.json)."""
    out = {}
    if (RESULTS / "u4_lambda.json").exists() and lambda_choice()["lambda"] == 0 and (PREDS / "u4a2").exists():
        out["u4a2"] = ("identical to u4a1: lambda = 0 was chosen on validation, so the consistency loss is off "
                       "and A2 is the same model as A1")
    return out


@lru_cache(maxsize=None)
def models():
    """Every trained model with predictions, in figure order (Frozen backbone first, then LoRA; updates in order)."""
    final = json.loads((RESULTS / "final_model.json").read_text())["code"]
    out = []
    for variant, (display, short, _, factors) in collect.FINAL.items():
        code = collect._u3_name(variant) if variant in ("u3", "u2u3", "u1u3", "full") else variant
        if not code or not (PREDS / code).exists() or code in dropped():
            continue
        short = "Frozen+Aug+Noise (A1)" if variant == "u4a1" else short
        out.append(Model(variant, code, display, short, "LoRA" if factors[0] else "Frozen", _updates(variant, factors),
                         final=code == final))
    return tuple(out)


def by_code(code):
    return next(m for m in models() if m.code == code)


def by_variant(variant):
    return next((m for m in models() if m.variant == variant), None)


def final_model():
    return next(m for m in models() if m.final)


# ---------------------------------------------------------------------------------------------------------------
# Reading saved results
# ---------------------------------------------------------------------------------------------------------------
def preds_file(code, testset, protocol, seed):
    return PREDS / code / f"{testset}__{protocol}__seed{seed}.npz"


@lru_cache(maxsize=None)
def load(code, testset, protocol, seed):
    """{generator: {"row", "label", "p", ...}}, the format ror.preds writes."""
    out = {}
    with np.load(preds_file(code, testset, protocol, seed)) as saved:
        for key in saved.files:
            generator, name = key.split("/")
            out.setdefault(generator, {})[name] = saved[key]
    return out


@lru_cache(maxsize=None)
def cutoffs():
    """{(code, seed): {"t_clean", "t_shared", "platt_slope", "platt_intercept"}}, fitted on validation by ror.calibrate."""
    table = pd.read_csv(RESULTS / "calibration_cutoffs.csv")
    return {(r.code, r.seed): r._asdict() for r in table.itertuples(index=False)}


def cutoff(code, seed, rule):
    return 0.5 if rule == "0.5" else cutoffs()[code, seed][rule]


def _scores(labels, p, t):
    pred = p > t
    real, fake = labels == 0, labels == 1
    return {"acc": (pred == labels).mean() * 100, "real_acc": (~pred[real]).mean() * 100,
            "fake_acc": pred[fake].mean() * 100, "auc": roc_auc_score(labels, p) * 100, "n": len(labels)}


@lru_cache(maxsize=None)
def _subset_rows(generator, protocol):
    """Rows every model was scored on under a damaged condition (the nested 1,000 + 1,000 subset)."""
    return load(models()[0].code, "genimage", protocol, SEEDS[0])[generator]["row"]


@lru_cache(maxsize=None)
def per_generator(code, testset, protocol, rule="t_clean", subset_of=None):
    """Per seed and generator: acc, real_acc, fake_acc (at the rule's cutoff), auc and n images.

    subset_of: score only the rows of that damaged condition (so clean and damaged use the same images)."""
    rows = []
    for seed in SEEDS:
        t = cutoff(code, seed, rule)
        for g, d in load(code, testset, protocol, seed).items():
            keep = np.isin(d["row"], _subset_rows(g, subset_of)) if subset_of else slice(None)
            rows.append({"seed": seed, "generator": g} | _scores(d["label"][keep], d["p"][keep], t))
    return pd.DataFrame(rows)


def summary(code, testset, protocol, metric, rule="t_clean", subset_of=None):
    """Mean over generators per seed, then mean and SD over seeds; n = images per seed."""
    frame = per_generator(code, testset, protocol, rule, subset_of)
    per_seed = frame.groupby("seed")[metric].mean()
    return {"mean": per_seed.mean(), "sd": per_seed.std(), "n_images": int(frame.groupby("seed")["n"].sum().iloc[0])}


def metric_rows(model_list, conditions, metrics_, rule="t_clean", subset_of=None):
    """The standard data table: one row per model, condition and metric."""
    rows = []
    for m in model_list:
        for testset, protocol, _ in conditions:
            for metric in metrics_:
                s = summary(m.code, testset, protocol, metric, rule, subset_of)
                rows.append({"model": m.display, "code": m.code, "testset": testset, "protocol": protocol,
                             "rule": rule if metric != "auc" else "none", "metric": metric} | s
                            | ({"subset_of": subset_of} if subset_of else {}))
    return pd.DataFrame(rows)


def csv(name):
    return pd.read_csv(RESULTS / name)


def tie_margin():
    """The tie margin written into the selection rule (final_summary.md), so it is never retyped here."""
    found = re.search(r"within ([0-9.]+) points", (RESULTS / "final_summary.md").read_text())
    return float(found.group(1))


def n_text(n):
    return f"{n:,}"


# ---------------------------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------------------------
def new_figure(style, rows=1, cols=1, height=1.0, **kwargs):
    width = STYLES[style]["width"]
    return plt.subplots(rows, cols, figsize=(width, width * ASPECT * height), **kwargs)


def _points(size):
    return FontProperties(size=size).get_size_in_points()


def titles(fig, title, subtitle):
    """Title and subtitle in a header band of fixed height (in inches), so no style leaves a gap or an overlap."""
    width, height = fig.get_size_inches()
    title_pt, sub_pt = _points("x-large"), _points("small")
    chars = int(width * 72 / (sub_pt * 0.55))  # characters per subtitle line at this font size
    lines = textwrap.wrap(subtitle, chars)
    pad = HEADER_PAD
    fig.text(0.01, 1 - pad / height, title, ha="left", va="top", fontsize="x-large", color=TEXT)
    sub_top = pad + title_pt * 1.45 / 72
    fig.text(0.01, 1 - sub_top / height, "\n".join(lines), ha="left", va="top", fontsize="small", color=MUTED,
             linespacing=1.3)
    fig.header_inches = sub_top + len(lines) * sub_pt * 1.35 / 72 + pad


def finish(fig):
    """Lay the axes out below the header (and the legend band, if a figure legend was added)."""
    height = fig.get_figheight()
    reserved = getattr(fig, "header_inches", 0) + getattr(fig, "legend_inches", 0)
    fig.tight_layout(rect=(0, 0, 1, 1 - reserved / height))


def chance_line(ax, horizontal=True):
    if horizontal:
        ax.axhline(CHANCE, color=AXIS, linewidth=1)
    else:
        ax.axvline(CHANCE, color=AXIS, linewidth=1)


def model_yticks(ax, model_list, fontsize="small"):
    ax.set_yticks(np.arange(len(model_list)), [m.label for m in model_list], fontsize=fontsize)
    for tick, m in zip(ax.get_yticklabels(), model_list):
        tick.set_fontweight("bold" if m.final else "normal")


def update_legend(fig, model_list, ncols=4):
    """Colour key (sets of updates) and hatch key (backbone) in a band under the header. Call after titles()."""
    keys = list(dict.fromkeys(m.updates for m in model_list))
    handles = [Patch(facecolor=UPDATE_COLORS[k], label=UPDATE_NAMES[k]) for k in keys]
    if {m.backbone for m in model_list} == {"Frozen", "LoRA"}:
        handles += [Patch(facecolor="white", edgecolor=MUTED, label="Frozen CLIP backbone"),
                    Patch(facecolor="white", edgecolor=MUTED, hatch=BACKBONE_STYLE["LoRA"]["hatch"],
                          label="LoRA CLIP backbone")]
    height = fig.get_figheight()
    rows = -(-len(handles) // ncols)
    fig.legend(handles=handles, frameon=False, fontsize="x-small", ncols=ncols, loc="upper left",
               bbox_to_anchor=(0.005, 1 - fig.header_inches / height))
    fig.legend_inches = rows * _points("x-small") * 1.9 / 72 + HEADER_PAD


def band_legend(fig, handles, labels, ncols=4):
    """A legend in its own band under the header, never on top of data. Call after titles(), before finish()."""
    height = fig.get_figheight()
    fig.legend(handles, labels, frameon=False, fontsize="x-small", ncols=ncols, loc="upper left",
               bbox_to_anchor=(0.005, 1 - fig.header_inches / height))
    fig.legend_inches = -(-len(labels) // ncols) * _points("x-small") * 1.9 / 72 + HEADER_PAD


def marker_key(fig, filled, hollow):
    """Key for filled vs hollow dots, in neutral grey (the hues mean models, not conditions)."""
    handles = [Line2D([], [], marker="o", linestyle="", color=AI_GREY, markersize=7),
               Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=AI_GREY,
                      markeredgewidth=2, markersize=7)]
    band_legend(fig, handles, [filled, hollow], ncols=2)


def axes_legend(fig, ax, ncols=4):
    band_legend(fig, *ax.get_legend_handles_labels(), ncols=ncols)


def hbar(ax, model_list, values, errors=None, fmt="{:.1f}", extra=None, left=CHANCE):
    y = np.arange(len(model_list))
    ax.barh(y, np.asarray(values) - left, left=left, height=0.72,
            color=[m.color for m in model_list], edgecolor=SURFACE,
            hatch=None, linewidth=0)
    for yi, m, v in zip(y, model_list, values):
        if BACKBONE_STYLE[m.backbone]["hatch"]:
            ax.barh(yi, v - left, left=left, height=0.72, color="none", edgecolor=SURFACE,
                    hatch=BACKBONE_STYLE[m.backbone]["hatch"], linewidth=0)
    if errors is not None:
        ax.errorbar(values, y, xerr=errors, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    for i, (yi, v) in enumerate(zip(y, values)):
        text = fmt.format(v) + (extra[i] if extra else "")
        ax.text(v + (errors[i] if errors is not None else 0) + 0.4, yi, text, va="center", fontsize="x-small", color=MUTED)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    model_yticks(ax, model_list)


def heatmap(ax, table, fmt="{:.1f}", vmin=None, vmax=None):
    values = table.to_numpy(dtype=float)
    vmin = np.nanmin(values) if vmin is None else vmin
    vmax = np.nanmax(values) if vmax is None else vmax
    ax.imshow(values, cmap=HEAT, vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            dark = (v - vmin) / (vmax - vmin + 1e-9) > DARK_CELL
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize="x-small", color="white" if dark else TEXT)
    ax.set_xticks(np.arange(table.shape[1]), table.columns, fontsize="x-small")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------------------------------------------
# Figures. Each returns (data, draw): data is the frame saved as data/<id>.csv, draw(style) returns the figure.
# ---------------------------------------------------------------------------------------------------------------
def f01_published_vs_our_head():
    base = csv("baseline.csv")
    base = base[base.protocol == "resize"]
    names = {"released_progan": "UnivFD, published weights (trained on ProGAN)",
             "retrained_sd14": "Frozen CLIP, our head (trained on SD v1.4)"}
    stats = base.groupby(["model", "generator"])["auc"].agg(["mean", "std", "count"]).reset_index()
    data = stats.rename(columns={"std": "sd", "count": "seeds"}).assign(metric="auc", protocol="resize",
                                                                        n_images=2 * TEST_PER_CLASS)
    data["model"] = data["model"].map(names)
    order = list(NAMES)

    def draw(style):
        fig, ax = new_figure(style)
        width = 0.38
        for i, (code, name) in enumerate(names.items()):
            rows = data[data.model == name].set_index("generator").loc[order]
            x = np.arange(len(order)) + (i - 0.5) * (width + 0.02)
            color = AI_GREY if code == "released_progan" else UPDATE_COLORS["none"]
            ax.bar(x, rows["mean"], width, color=color, label=name, yerr=rows["sd"].fillna(0),
                   error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
            for xi, v in zip(x, rows["mean"]):
                ax.text(xi, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize="x-small", color=MUTED)
        chance_line(ax)
        ax.set_xticks(np.arange(len(order)), [NAMES[g] for g in order], fontsize="small")
        ax.set_ylim(0, 105)
        ax.set_ylabel("ROC-AUC (%), axis from 0")
        titles(fig, "The published detector vs the same model retrained on Stable Diffusion",
               f"Clean GenImage test, {n_text(2 * TEST_PER_CLASS)} images per generator. Published head: 1 run; "
               f"our head: mean ± SD of {len(SEEDS)} seeds")
        axes_legend(fig, ax, ncols=2)
        finish(fig)
        return fig

    return data, draw


def f03_all_models_clean():
    ms = list(models())
    data = metric_rows(ms, CONDITIONS[:1], ["acc", "auc"])
    ref = data[data.code == "retrained_sd14"].set_index("metric")["mean"]
    data["delta_vs_frozen_clip"] = data["mean"] - data["metric"].map(ref)

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.15, sharey=True)
        for ax, metric, name in zip(axes, ["acc", "auc"], ["Accuracy at the validation cutoff", "ROC-AUC (no cutoff)"]):
            rows = data[data.metric == metric].set_index("code").loc[[m.code for m in ms]]
            extra = [f"  ({d:+.1f})" if c != "retrained_sd14" else "" for c, d in zip(rows.index, rows["delta_vs_frozen_clip"])]
            hbar(ax, ms, rows["mean"].to_numpy(), rows["sd"].fillna(0).to_numpy(), extra=extra)
            ax.set_xlim(CHANCE, 104)
            ax.set_title(name, loc="left", fontsize="medium")
            ax.set_xlabel("% (axis starts at chance, 50)")
        axes[0].invert_yaxis()
        n = data["n_images"].iloc[0]
        titles(fig, "Every model on clean test images",
               f"GenImage, 8 generators, {n_text(n)} images; mean ± SD of {len(SEEDS)} seeds; "
               f"in brackets: difference from Frozen CLIP; cutoff fitted on validation (t_clean)")
        update_legend(fig, ms)
        finish(fig)
        return fig

    return data, draw


def f04_combination_heatmap():
    ms = list(models())
    data = metric_rows(ms, CONDITIONS, ["acc", "auc"])

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.3, sharey=True)
        for ax, metric, name in zip(axes, ["acc", "auc"], ["Accuracy (%) at the validation cutoff", "ROC-AUC (%)"]):
            table = data[data.metric == metric].pivot(index="code", columns="protocol", values="mean")
            table = table.loc[[m.code for m in ms], [p for _, p, _ in CONDITIONS]]
            table.columns = [label for _, _, label in CONDITIONS]
            heatmap(ax, table)
            ax.set_title(name, loc="left", fontsize="medium")
        model_yticks(axes[0], ms)
        titles(fig, "All model combinations at a glance",
               f"GenImage mean over 8 generators and {len(SEEDS)} seeds. Clean: {n_text(2 * TEST_PER_CLASS * len(GENERATORS))} "
               f"images; damaged and format-matched: {n_text(2 * DAMAGED_PER_CLASS * len(GENERATORS))}; shared = {SHARED_TEXT}")
        finish(fig)
        return fig

    return data, draw


def _combination(backbone, aug, noise):
    variant = {(0, 0): None, (1, 0): "u2v2", (0, 1): "u3", (1, 1): "u2u3"}[aug, noise] if backbone == "Frozen" else \
        {(0, 0): "u1_r8", (1, 0): "u1u2_r8", (0, 1): "u1u3", (1, 1): "full"}[aug, noise]
    return by_variant(variant or "retrained_sd14")


def f05_factor_grid():
    panels = [c for c in CONDITIONS if c[1] in ("resize", "shared", "matched")]
    rows = []
    for backbone in ("Frozen", "LoRA"):
        for aug in (0, 1):
            for noise in (0, 1):
                m = _combination(backbone, aug, noise)
                for testset, protocol, _ in panels:
                    for metric in ("acc", "auc"):
                        rows.append({"backbone": backbone, "sharing_aug": aug, "noise": noise, "model": m.display,
                                     "code": m.code, "testset": testset, "protocol": protocol, "metric": metric,
                                     "rule": "t_clean" if metric == "acc" else "none"}
                                    | summary(m.code, testset, protocol, metric))
    data = pd.DataFrame(rows)

    def draw(style):
        fig, axes = new_figure(style, 2, 3, height=1.25)
        acc = data[data.metric == "acc"]
        vmin, vmax = acc["mean"].min(), acc["mean"].max()
        for i, backbone in enumerate(("Frozen", "LoRA")):
            for j, (_, protocol, label) in enumerate(panels):
                ax = axes[i, j]
                cell = data[(data.backbone == backbone) & (data.protocol == protocol)]
                grid = cell[cell.metric == "acc"].pivot(index="noise", columns="sharing_aug", values="mean")
                auc_ = cell[cell.metric == "auc"].pivot(index="noise", columns="sharing_aug", values="mean")
                ax.imshow(grid.to_numpy(), cmap=HEAT, vmin=vmin, vmax=vmax)
                for (r, c), v in np.ndenumerate(grid.to_numpy()):
                    dark = (v - vmin) / (vmax - vmin) > DARK_CELL
                    ax.text(c, r, f"{v:.1f}\nAUC {auc_.iloc[r, c]:.1f}", ha="center", va="center", fontsize="x-small",
                            color="white" if dark else TEXT)
                ax.set_xticks([0, 1], ["no Aug", "Sharing Aug"], fontsize="x-small")
                ax.set_yticks([0, 1], ["no Noise", "Noise"], fontsize="x-small")
                ax.grid(False)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title(f"{backbone} CLIP, {LABEL[protocol].lower()}", loc="left", fontsize="small")
        titles(fig, "What each update adds: the 2 × 2 × 2 design",
               f"Cell: accuracy at the validation cutoff (%), AUC below; mean of 8 generators and {len(SEEDS)} seeds; "
               f"shared = {SHARED_TEXT}")
        finish(fig)
        return fig

    return data, draw


def f06_effects_forest():
    data = csv("analysis_factorial.csv")
    data = data[data.protocol.isin(["resize", "shared", "matched"])]
    effects = list(dict.fromkeys(data.effect))

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.1, sharey=True)
        offsets = {"resize": -0.22, "shared": 0, "matched": 0.22}
        for ax, metric in zip(axes, ["acc", "auc"]):
            for protocol, offset in offsets.items():
                rows = data[(data.metric == metric) & (data.protocol == protocol)].set_index("effect").loc[effects]
                y = np.arange(len(effects)) + offset
                err = [rows["estimate"] - rows["lo"], rows["hi"] - rows["estimate"]]
                ax.errorbar(rows["estimate"], y, xerr=err, fmt=CONDITION_MARKERS[protocol], color=CONDITION_GREYS[protocol],
                            capsize=3, markersize=7, label=LABEL[protocol])
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.set_yticks(np.arange(len(effects)), [e.replace(" x ", " × ") for e in effects], fontsize="small")
            ax.set_xlabel(("Accuracy" if metric == "acc" else "ROC-AUC") + " effect (percentage points)")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        axes[0].invert_yaxis()
        titles(fig, "Main effects and two-way interactions of the three updates",
               "Effect = mean over the 8 combinations (main effect: on minus off); interaction = (effect with the other "
               "update on) minus (off). Bars: 95% bootstrap CI over images; cutoff 0.5, seed-averaged P(AI)")
        axes_legend(fig, axes[0])
        finish(fig)
        return fig

    return data, draw


def f07_robustness_all():
    ms = list(models())
    rows = []
    for m in ms:
        for testset, protocol, _ in DAMAGE:
            for metric in ("acc", "auc"):
                s = summary(m.code, testset, protocol, metric,
                            subset_of="shared" if protocol == "resize" else None)
                rows.append({"model": m.display, "code": m.code, "backbone": m.backbone, "testset": testset,
                             "protocol": protocol, "metric": metric, "rule": "t_clean" if metric == "acc" else "none"} | s)
    data = pd.DataFrame(rows)
    order = [p for _, p, _ in DAMAGE]

    def draw(style):
        fig, axes = new_figure(style, 2, 2, height=1.35, sharex=True, sharey="row")
        x = np.arange(len(order))
        for col, backbone in enumerate(("Frozen", "LoRA")):
            for row, metric in enumerate(("acc", "auc")):
                ax = axes[row, col]
                for m in [m for m in ms if m.backbone == backbone]:
                    r = data[(data.code == m.code) & (data.metric == metric)].set_index("protocol").loc[order]
                    st = BACKBONE_STYLE[backbone]
                    ax.fill_between(x, r["mean"] - r["sd"].fillna(0), r["mean"] + r["sd"].fillna(0), color=m.color, alpha=0.12,
                                    linewidth=0)
                    ax.plot(x, r["mean"], color=m.color, linestyle=st["line"], marker=st["marker"], markersize=7,
                            linewidth=3.5 if m.final else 2, markeredgecolor=SURFACE, markeredgewidth=1.5, label=m.label)
                chance_line(ax)
                ax.set_ylim(CHANCE - 5, 100)
                if col == 0:
                    ax.set_ylabel(("Accuracy" if metric == "acc" else "ROC-AUC") + " (%)\n(axis from 45)", fontsize="small")
                if row == 0:
                    ax.set_title(f"{backbone} CLIP backbone", loc="left", fontsize="medium")
                else:
                    ax.legend(frameon=False, fontsize="xx-small", loc="lower left", ncols=2)
                ax.set_xticks(x, [LABEL[p] for p in order], fontsize="x-small")
        titles(fig, "Accuracy and AUC as test images are compressed and shared",
               f"Same {n_text(2 * DAMAGED_PER_CLASS * len(GENERATORS))} images at every point (nested 1,000 + 1,000 per "
               f"generator); mean of 8 generators, band ± SD of {len(SEEDS)} seeds; accuracy at the validation cutoff; "
               f"shared = {SHARED_TEXT}")
        finish(fig)
        return fig

    return data, draw


def f08_real_fake_all():
    ms = list(models())
    data = metric_rows(ms, [c for c in CONDITIONS if c[1] in ("resize", "shared")], ["real_acc", "fake_acc"])

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.15, sharey=True)
        y = np.arange(len(ms))
        for ax, metric, name in zip(axes, ["real_acc", "fake_acc"], ["Real images called real", "AI images called AI"]):
            clean = data[(data.metric == metric) & (data.protocol == "resize")].set_index("code").loc[[m.code for m in ms]]
            shared = data[(data.metric == metric) & (data.protocol == "shared")].set_index("code").loc[[m.code for m in ms]]
            for yi, c, s, m in zip(y, clean["mean"], shared["mean"], ms):
                ax.plot([c, s], [yi, yi], color=m.color, linewidth=2)
            ax.scatter(clean["mean"], y, color=[m.color for m in ms], s=60, zorder=3, label="clean", edgecolor=SURFACE)
            ax.scatter(shared["mean"], y, facecolor=SURFACE, edgecolor=[m.color for m in ms], s=60, zorder=3,
                       linewidth=2, label="shared")
            ax.set_xlim(0, 101)
            ax.set_title(name, loc="left", fontsize="medium")
            ax.set_xlabel("% (axis from 0)")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            model_yticks(ax, ms)
        axes[1].invert_yaxis()
        titles(fig, "Why accuracy drops: real and AI images, clean (filled) vs shared (open)",
               f"Mean of 8 generators and {len(SEEDS)} seeds, at each model's validation cutoff; shared = {SHARED_TEXT}")
        marker_key(fig, "clean", "shared")
        finish(fig)
        return fig

    return data, draw


def f09_per_generator_heatmap():
    ms = list(models())
    rows = []
    for m in ms:
        for testset, protocol, _ in [c for c in CONDITIONS if c[1] in ("resize", "shared")]:
            frame = per_generator(m.code, testset, protocol)
            for g, part in frame.groupby("generator"):
                rows.append({"model": m.display, "code": m.code, "testset": testset, "protocol": protocol, "generator": g,
                             "metric": "auc", "mean": part["auc"].mean(), "sd": part["auc"].std(),
                             "n_images": int(part["n"].iloc[0])})
    data = pd.DataFrame(rows)
    order = list(NAMES)

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.3, sharey=True)
        for ax, protocol, name in zip(axes, ["resize", "shared"], ["Clean", f"Shared ({SHARED_TEXT})"]):
            table = data[data.protocol == protocol].pivot(index="code", columns="generator", values="mean")
            table = table.loc[[m.code for m in ms], order]
            table.columns = [NAMES[g].replace("\n(training)", "*") for g in order]
            heatmap(ax, table, fmt="{:.0f}", vmin=CHANCE, vmax=100)
            ax.tick_params(axis="x", labelrotation=35)
            plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
            ax.set_title(f"{name}: ROC-AUC (%)", loc="left", fontsize="medium")
        model_yticks(axes[0], ms)
        titles(fig, "ROC-AUC per generator",
               f"* = training generator (SD v1.4). Mean of {len(SEEDS)} seeds; clean: {n_text(2 * TEST_PER_CLASS)} images per "
               f"generator, shared: {n_text(2 * DAMAGED_PER_CLASS)}")
        finish(fig)
        return fig

    return data, draw


def f10_significance_forest():
    data = csv("final_significance.csv")
    data = data[(data.generators == "all 8") & data.protocol.isin(["resize", "shared", "matched"])]
    ms = [m for m in models() if m.display in set(data.model)]

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.15, sharey=True)
        offsets = {"resize": -0.24, "shared": 0, "matched": 0.24}
        for ax, metric in zip(axes, ["acc", "auc"]):
            for protocol, offset in offsets.items():
                rows = data[data.protocol == protocol].set_index("model").loc[[m.display for m in ms]]
                y = np.arange(len(ms)) + offset
                err = [rows[f"{metric}_diff"] - rows[f"{metric}_diff_lo"], rows[f"{metric}_diff_hi"] - rows[f"{metric}_diff"]]
                ax.errorbar(rows[f"{metric}_diff"], y, xerr=err, fmt=CONDITION_MARKERS[protocol], markersize=6, capsize=2,
                            color=CONDITION_GREYS[protocol], label=LABEL[protocol])
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.set_xlabel(("Accuracy" if metric == "acc" else "ROC-AUC") + " minus Frozen CLIP (points)")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            model_yticks(ax, ms)
        axes[1].invert_yaxis()
        titles(fig, "Difference from Frozen CLIP, with 95% confidence intervals",
               "Paired on the same images; P(AI) averaged over 3 seeds; cutoff 0.5; bootstrap over images "
               "(1,000 resamples); an interval clear of 0 is a real difference (McNemar p in the data file)")
        axes_legend(fig, axes[0])
        finish(fig)
        return fig

    return data, draw


MAIN_COLUMNS = [("resize", "acc"), ("resize", "auc"), ("jpeg50", "acc"), ("shared", "acc"), ("shared", "auc"),
                ("matched", "acc"), ("matched", "auc")]


def f11_main_table():
    ms = list(models())
    wanted = [c for c in CONDITIONS if c[1] in {p for p, _ in MAIN_COLUMNS}]
    data = metric_rows(ms, wanted, ["acc", "auc"])
    data = data[[(p, m) in MAIN_COLUMNS for p, m in zip(data.protocol, data.metric)]]

    def table_text():
        cells, best = [], {}
        for p, metric in MAIN_COLUMNS:
            col = data[(data.protocol == p) & (data.metric == metric)]
            best[p, metric] = col["mean"].max()
        for m in ms:
            row = []
            for p, metric in MAIN_COLUMNS:
                r = data[(data.code == m.code) & (data.protocol == p) & (data.metric == metric)].iloc[0]
                row.append((f"{r['mean']:.1f} ± {r['sd']:.1f}", np.isclose(r["mean"], best[p, metric])))
            cells.append(row)
        return cells

    header = [f"{LABEL[p].replace('Format-matched', 'Matched')}\n{'accuracy' if m == 'acc' else 'AUC'}" for p, m in MAIN_COLUMNS]

    def draw(style):
        fig, ax = new_figure(style, height=1.0)
        ax.axis("off")
        cells = table_text()
        table = ax.table(cellText=[[t for t, _ in row] for row in cells], rowLabels=[m.label for m in ms],
                         colLabels=header, loc="upper center", cellLoc="center", bbox=(0.2, 0, 0.8, 1))
        table.auto_set_font_size(False)
        table.set_fontsize(_points("small"))
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(color=MUTED, fontweight="bold")
            elif c >= 0 and cells[r - 1][c][1]:
                cell.set_text_props(fontweight="bold")
            if c == -1 and r > 0:
                cell.set_text_props(ha="left", fontweight="bold" if ms[r - 1].final else "normal")
        titles(fig, "Main results",
               f"Mean ± SD of {len(SEEDS)} seeds over 8 generators. Accuracy at the validation cutoff; bold = best per "
               f"column. Clean: {n_text(2 * TEST_PER_CLASS * len(GENERATORS))} images; others: "
               f"{n_text(2 * DAMAGED_PER_CLASS * len(GENERATORS))}; shared = {SHARED_TEXT}")
        finish(fig)
        return fig

    def markdown():
        lines = ["| Model | " + " | ".join(h.replace("\n", " ") for h in header) + " |", "|---|" + "---|" * len(header)]
        for m, row in zip(ms, table_text()):
            texts = [f"**{t}**" if b else t for t, b in row]
            lines.append(f"| {'**' + m.display + ' (final)**' if m.final else m.display} | " + " | ".join(texts) + " |")
        return "\n".join(lines) + "\n"

    draw.markdown = markdown
    return data, draw


def f12_u2_v1_vs_v2():
    u2 = csv("u2.csv")
    names = {"retrained_sd14": "Frozen CLIP", "u2": "+ Sharing Aug, version 1",
             "u2v2": "+ Sharing Aug, version 2 (platform downsizing first)"}
    order = [p for _, p, _ in DAMAGE]
    per_seed = u2[u2.model.isin(names)].groupby(["model", "protocol", "seed"])["acc"].mean()
    data = per_seed.groupby(["model", "protocol"]).agg(["mean", "std"]).reset_index().rename(columns={"std": "sd"})
    data = data.assign(metric="acc", rule="0.5", display=data.model.map(names))
    colors = {"retrained_sd14": UPDATE_COLORS["none"], "u2": REAL_GREY, "u2v2": UPDATE_COLORS["aug"]}

    def draw(style):
        fig, ax = new_figure(style)
        x = np.arange(len(order))
        for code, name in names.items():
            r = data[data.model == code].set_index("protocol").loc[order]
            ax.plot(x, r["mean"], color=colors[code], marker="o", linewidth=2, markersize=8, markeredgecolor=SURFACE,
                    label=name)
            ax.text(x[-1] + 0.08, r["mean"].iloc[-1], f"{r['mean'].iloc[-1]:.1f}", va="center", fontsize="x-small",
                    color=MUTED)
        chance_line(ax)
        ax.set_xticks(x, [LABEL[p] for p in order])
        ax.set_ylim(CHANCE, 85)
        ax.set_ylabel("Accuracy (%), axis from chance (50)")
        titles(fig, "Sharing augmentation: the order of the damage matters",
               f"Frozen CLIP heads, GenImage mean over 8 generators and {len(SEEDS)} seeds, cutoff 0.5, "
               f"{n_text(2 * TEST_PER_CLASS)} images per generator; shared = {SHARED_TEXT}")
        axes_legend(fig, ax, ncols=3)
        finish(fig)
        return fig

    return data, draw


def f13_lora_rank_sweep():
    rows = []
    for path in sorted(RESULTS.glob("u1_r*_seed0.csv")):
        frame = pd.read_csv(path)
        frame = frame[frame.protocol == "resize"]
        rank = int(re.search(r"u1_r(\d+)_", path.name).group(1))
        for metric in ("acc", "auc"):
            rows.append({"rank": rank, "metric": metric, "mean": frame[metric].mean(), "seed": 0, "rule": "0.5",
                         "protocol": "resize"})
    data = pd.DataFrame(rows).sort_values("rank")

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=0.85)
        for ax, metric, name in zip(axes, ["acc", "auc"], ["Accuracy (cutoff 0.5)", "ROC-AUC"]):
            r = data[data.metric == metric]
            x = np.arange(len(r))
            ax.bar(x, r["mean"] - CHANCE, bottom=CHANCE, width=0.6, color=UPDATE_COLORS["none"], hatch="///",
                   edgecolor=SURFACE, linewidth=0)
            for xi, v in zip(x, r["mean"]):
                ax.text(xi, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize="small", color=MUTED)
            ax.set_xticks(x, [f"rank {k}" for k in r["rank"]])
            ax.set_ylim(CHANCE, 100)
            ax.set_title(name, loc="left", fontsize="medium")
            ax.set_ylabel("% (axis from chance, 50)")
        titles(fig, "LoRA rank: 4, 8 or 16",
               f"LoRA CLIP, seed 0, clean GenImage, mean over 8 generators; rank 8 was kept for every LoRA model")
        finish(fig)
        return fig

    return data, draw


def _u4_run(variant):
    """Training-run name behind a U4 model, as ror.zoo.u4_run builds it (zoo needs torch, so it is not imported)."""
    lam = 0.0 if variant == "u4a1" else lambda_choice()["lambda"]
    base, gate = {"u4a1": ("u4f", "plain"), "u4a2": ("u4f", "plain"), "u4f": ("u4f", "cue"), "u4l": ("u4l", "cue")}[variant]
    return f"{base}_{gate}_lam{lam:g}"


def f14_training_curves():
    groups = [("LoRA (by training step)", "step", [by_variant("u1_r8"), by_variant("u1u2_r8")]),
              ("Noise branch (by epoch)", "epoch", [by_variant(v) for v in ("u3", "u2u3", "u1u3", "full")]),
              ("Robust noise branch, U4 (by epoch)", "epoch", [by_variant(v) for v in ("u4a1", "u4f", "u4l")])]
    rows = []
    for panel, x_name, ms in groups:
        for m in [m for m in ms if m]:
            run = _u4_run(m.variant) if m.variant.startswith("u4") else m.code
            for seed in SEEDS:
                path = RESULTS / f"trainlog_{run}_seed{seed}.csv"
                if path.exists():
                    log = pd.read_csv(path)
                    for x, v in zip(log[x_name], log["val_acc"]):
                        rows.append({"panel": panel, "model": m.display, "code": m.code, "run": run, "seed": seed,
                                     "x": x, "x_name": x_name, "val_acc": v * 100})
    data = pd.DataFrame(rows)

    def draw(style):
        fig, axes = new_figure(style, 1, 3, height=0.95)
        for ax, (panel, x_name, ms) in zip(axes, groups):
            for m in [m for m in ms if m]:
                part = data[(data.panel == panel) & (data.code == m.code)]
                for seed, log in part.groupby("seed"):
                    ax.plot(log["x"], log["val_acc"], color=m.color, linestyle=BACKBONE_STYLE[m.backbone]["line"],
                            linewidth=2 if seed == SEEDS[0] else 1, alpha=1 if seed == SEEDS[0] else 0.6,
                            label=m.label if seed == SEEDS[0] else None)
            ax.set_title(panel, loc="left", fontsize="small")
            ax.set_xlabel(x_name, fontsize="small")
            ax.legend(frameon=False, fontsize="xx-small", loc="lower right")
        axes[0].set_ylabel("Validation accuracy (%)")
        titles(fig, "Training curves",
               "SD v1.4 validation images no model trained on; thick line seed 0, thin lines the other seeds; "
               "U4: mean of format-matched and damaged validation accuracy; x = 0 is the starting model")
        finish(fig)
        return fig

    return data, draw


def f15_fusion_choice():
    rows = []
    for variant in ("u3", "u2u3", "u1u3", "full"):
        chosen = collect._u3_name(variant)
        for fusion in ("concat", "gate"):
            for seed in SEEDS:
                log = pd.read_csv(RESULTS / f"trainlog_{variant}_{fusion}_seed{seed}.csv")
                rows.append({"variant": variant, "model": collect.FINAL[variant][0], "fusion": fusion, "seed": seed,
                             "best_val_acc": log["val_acc"].iloc[1:].max() * 100, "chosen": chosen == f"{variant}_{fusion}"})
    data = pd.DataFrame(rows)

    def draw(style):
        fig, ax = new_figure(style, height=0.9)
        variants = list(dict.fromkeys(data.variant))
        for i, variant in enumerate(variants):
            for j, fusion in enumerate(("concat", "gate")):
                part = data[(data.variant == variant) & (data.fusion == fusion)]
                x = i + (j - 0.5) * 0.36
                m = by_variant(variant)
                ax.bar(x, part["best_val_acc"].mean(), 0.34, color=m.color if part["chosen"].iloc[0] else GRID,
                       yerr=part["best_val_acc"].std(), error_kw={"ecolor": TEXT, "capsize": 2})
                ax.text(x, part["best_val_acc"].mean() + 0.6, f"{fusion}\n{part['best_val_acc'].mean():.2f}", ha="center",
                        va="bottom", fontsize="x-small", color=TEXT if part["chosen"].iloc[0] else MUTED)
        ax.set_xticks(np.arange(len(variants)), [by_variant(v).short for v in variants])
        lo = np.floor(data["best_val_acc"].min()) - 3
        ax.set_ylim(lo, 100)
        ax.set_ylabel(f"Best validation accuracy (%), axis from {lo:.0f}")
        titles(fig, "Concat or gate fusion: chosen on validation, never on test",
               f"Each noise model's best validation accuracy, mean ± SD of {len(SEEDS)} seeds; coloured = the fusion kept")
        finish(fig)
        return fig

    return data, draw


def f16_format_audit():
    data = csv("format_audit.csv")
    data["jpeg_share"] = data["JPEG"] / data["images"] * 100

    def draw(style):
        fig, axes = new_figure(style, 1, 3, height=1.0)
        test = data[data.split == "test"]
        gens = [g for g in NAMES if g in set(test.generator)]
        y = np.arange(len(gens))
        for k, (label, color) in enumerate([("real", REAL_GREY), ("AI", AI_GREY)]):
            part = test[test.label == label].set_index("generator").loc[gens]
            axes[0].barh(y + (k - 0.5) * 0.38, part["jpeg_share"], 0.36, color=color, label=f"{label} images")
            for yi, v in zip(y + (k - 0.5) * 0.38, part["jpeg_share"]):
                axes[0].text(v + 2, yi, f"{v:.0f}%", va="center", fontsize="xx-small", color=MUTED)
            axes[2].errorbar(part["short_side_q50"], y + (k - 0.5) * 0.3,
                             xerr=[part["short_side_q50"] - part["short_side_q5"], part["short_side_q95"] - part["short_side_q50"]],
                             fmt="o", color=color, capsize=2, label=f"{label} images")
        real = test[test.label == "real"].set_index("generator").loc[gens]
        axes[1].errorbar(real["quality_q50"], y, xerr=[real["quality_q50"] - real["quality_q5"],
                                                       real["quality_q95"] - real["quality_q50"]],
                         fmt="o", color=REAL_GREY, capsize=2)
        for ax, title, xlabel in zip(axes, ["Saved as JPEG", "JPEG quality, real images", "Shorter side"],
                                     ["% of images", "quality (median, 5th–95th percentile)", "pixels (median, 5–95%)"]):
            ax.set_yticks(y, [NAMES[g].replace("\n", " ") for g in gens], fontsize="x-small")
            ax.invert_yaxis()
            ax.set_title(title, loc="left", fontsize="medium")
            ax.set_xlabel(xlabel, fontsize="x-small")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        for ax in axes[1:]:
            ax.set_yticklabels([])
        axes[0].set_xlim(0, 115)
        titles(fig, "GenImage's format shortcut: every real image is a JPEG, every AI image a PNG",
               "Test split, all images; the training split (SD v1.4) is the same. AI images also come in a few fixed sizes")
        axes_legend(fig, axes[0])
        finish(fig)
        return fig

    return data, draw


def f17_clean_vs_matched():
    ms = list(models())
    data = metric_rows(ms, [c for c in CONDITIONS if c[1] in ("resize", "matched")], ["acc", "auc"])
    drop = data[data.metric == "acc"].pivot(index="code", columns="protocol", values="mean")
    order = (drop["resize"] - drop["matched"]).sort_values(ascending=False).index
    ordered = [by_code(c) for c in order]

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=1.15, sharey=True)
        y = np.arange(len(ordered))
        for ax, metric, name in zip(axes, ["acc", "auc"], ["Accuracy at the validation cutoff", "ROC-AUC"]):
            t = data[data.metric == metric].pivot(index="code", columns="protocol", values="mean").loc[order]
            for yi, (c, mt), m in zip(y, t[["resize", "matched"]].to_numpy(), ordered):
                ax.plot([c, mt], [yi, yi], color=m.color, linewidth=2)
                ax.text(max(c, mt) + 0.6, yi, f"{mt - c:+.1f}", va="center", fontsize="x-small", color=MUTED)
            ax.scatter(t["resize"], y, color=[m.color for m in ordered], s=60, zorder=3, edgecolor=SURFACE, label="clean")
            ax.scatter(t["matched"], y, facecolor=SURFACE, edgecolor=[m.color for m in ordered], linewidth=2, s=60, zorder=3,
                       label="format-matched")
            ax.set_xlim(CHANCE + 10, 100)
            ax.set_title(name, loc="left", fontsize="medium")
            ax.set_xlabel("% (axis from 60)")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            model_yticks(ax, ordered)
        axes[1].invert_yaxis()
        titles(fig, "Clean vs format-matched test: how much of each model's score was the file format?",
               f"Format-matched: real and AI images saved the same way, {n_text(2 * DAMAGED_PER_CLASS * len(GENERATORS))} "
               f"images; sorted by the accuracy drop (number = matched minus clean); mean of {len(SEEDS)} seeds")
        marker_key(fig, "clean", "format-matched")
        finish(fig)
        return fig

    return data, draw


def f18_blockiness_probe():
    probe = csv("format_probe.csv")
    rows = [{"model": "Blockiness-only detector", "code": "format_probe", "protocol": p, "metric": metric,
             "mean": part[metric].mean(), "sd": np.nan, "rule": "0.5" if metric == "acc" else "none"}
            for p, part in probe.groupby("protocol") for metric in ("acc", "auc")]
    two = [by_variant("retrained_sd14"), by_variant("u3")]
    data = pd.concat([pd.DataFrame(rows),
                      metric_rows(two, [c for c in CONDITIONS if c[1] in ("resize", "matched")], ["acc"], rule="0.5"),
                      metric_rows(two, [c for c in CONDITIONS if c[1] in ("resize", "matched")], ["auc"])],
                     ignore_index=True)
    names = ["Blockiness-only detector"] + [m.display for m in two]
    colors = [AI_GREY] + [m.color for m in two]

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=0.9, sharey=True)
        for ax, metric, title in zip(axes, ["acc", "auc"], ["Accuracy (cutoff 0.5)", "ROC-AUC"]):
            for i, (name, color) in enumerate(zip(names, colors)):
                for j, protocol in enumerate(("resize", "matched")):
                    v = data[(data.model == name) & (data.metric == metric) & (data.protocol == protocol)]["mean"].iloc[0]
                    x = i + (j - 0.5) * 0.38
                    ax.bar(x, v, 0.36, color=color if protocol == "resize" else SURFACE, edgecolor=color, linewidth=2,
                           label=LABEL[protocol] if i == 0 else None)
                    ax.text(x, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize="x-small", color=MUTED)
            chance_line(ax)
            ax.set_xticks(np.arange(len(names)), [n.replace(" + ", "\n+ ") for n in names], fontsize="x-small")
            ax.set_ylim(0, 105)
            ax.set_title(title, loc="left", fontsize="medium")
            ax.set_ylabel("% (axis from 0)")
        titles(fig, "Can JPEG blockiness alone tell real from AI?",
               "A logistic regression on blockiness features only, next to two CLIP detectors; filled = clean test, "
               "outline = format-matched; mean over 8 generators")
        axes_legend(fig, axes[0])
        finish(fig)
        return fig

    return data, draw


def f19_cutoff_rules():
    test = csv("calibration_test.csv")
    test = test[test.protocol.isin(["resize", "shared"])]
    per_seed = test.groupby(["model", "code", "protocol", "rule", "seed"])[["acc", "auc"]].mean()
    data = per_seed.groupby(["model", "code", "protocol", "rule"]).agg(["mean", "std"])
    data.columns = [f"{a}_{b}" for a, b in data.columns]
    data = data.reset_index()
    ms = [m for m in models() if m.code in set(data.code)]
    rule_names = {"0.5": "0.5", "t_clean": "clean-validation cutoff", "t_shared": "damage-aware validation cutoff"}

    def draw(style):
        fig, axes = new_figure(style, 1, 3, height=1.15, sharey=True, gridspec_kw={"width_ratios": [3, 3, 2]})
        y = np.arange(len(ms))
        for ax, protocol in zip(axes[:2], ("resize", "shared")):
            for rule, offset in zip(RULE_GREYS, (-0.22, 0, 0.22)):
                r = data[(data.protocol == protocol) & (data.rule == rule)].set_index("code").loc[[m.code for m in ms]]
                ax.scatter(r["acc_mean"], y + offset, marker=RULE_MARKERS[rule], color=RULE_GREYS[rule], s=40, zorder=3,
                           label=rule_names[rule])
            ax.set_title(f"Accuracy, {LABEL[protocol].lower()}", loc="left", fontsize="medium")
            ax.set_xlabel("% ")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        for protocol, offset in (("resize", -0.15), ("shared", 0.15)):
            r = data[(data.protocol == protocol) & (data.rule == "0.5")].set_index("code").loc[[m.code for m in ms]]
            axes[2].scatter(r["auc_mean"], y + offset, marker=CONDITION_MARKERS[protocol], color=CONDITION_GREYS[protocol],
                            s=40, label=LABEL[protocol])
        axes[2].set_title("ROC-AUC (no cutoff)", loc="left", fontsize="medium")
        axes[2].grid(True, axis="x")
        model_yticks(axes[0], ms)
        axes[0].invert_yaxis()
        titles(fig, "Is a gap the model or the cutoff?",
               f"Accuracy under three cutoffs, all fitted on validation images; AUC ignores the cutoff. Mean of 8 "
               f"generators and {len(SEEDS)} seeds; shared = {SHARED_TEXT}")
        h1, l1 = axes[1].get_legend_handles_labels()
        h2, l2 = axes[2].get_legend_handles_labels()
        band_legend(fig, h1 + h2, l1 + ["AUC, " + x.lower() for x in l2], ncols=5)
        finish(fig)
        return fig

    return data, draw


SHIFT_MODELS = ("retrained_sd14", "u3", "u1_r8")


def f20_score_shift():
    ms = [by_variant(v) for v in SHIFT_MODELS] + [final_model()]
    ms = list(dict.fromkeys(ms))
    seed, bins = SEEDS[0], np.linspace(0, 1, 41)
    rows = []
    for m in ms:
        for protocol in ("resize", "shared"):
            preds_ = load(m.code, "genimage", protocol, seed)
            for label, name in ((0, "real"), (1, "AI")):
                p = np.concatenate([d["p"][d["label"] == label] for d in preds_.values()])
                counts, _ = np.histogram(p, bins=bins, density=True)
                rows += [{"model": m.display, "code": m.code, "protocol": protocol, "label": name, "seed": seed,
                          "bin_lo": lo, "bin_hi": hi, "density": c} for lo, hi, c in zip(bins[:-1], bins[1:], counts)]
    data = pd.DataFrame(rows)

    def draw(style):
        fig, axes = new_figure(style, 2, len(ms), height=1.2, sharex=True)
        for j, m in enumerate(ms):
            cut = {r: cutoff(m.code, seed, r) for r in RULE_GREYS}
            for i, protocol in enumerate(("resize", "shared")):
                ax = axes[i, j]
                for label, color in (("real", REAL_GREY), ("AI", AI_GREY)):
                    part = data[(data.code == m.code) & (data.protocol == protocol) & (data.label == label)]
                    ax.stairs(part["density"], np.append(part["bin_lo"].to_numpy(), part["bin_hi"].iloc[-1]),
                              color=color, linewidth=2, label=f"{label} images")
                for rule, t in cut.items():
                    ax.axvline(t, color=RULE_GREYS[rule], linestyle=":" if rule == "0.5" else "--", linewidth=1.5,
                               label={"0.5": "0.5", "t_clean": "clean-val cutoff", "t_shared": "damage-aware cutoff"}[rule])
                ax.set_yscale("log")
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(m.label, loc="left", fontsize="small", color=TEXT)
                if j == 0:
                    ax.set_ylabel(LABEL[protocol], fontsize="small")
                if i == 1:
                    ax.set_xlabel("P(AI)", fontsize="small")
        titles(fig, "Sharing shifts the scores: P(AI) of real and AI images, clean vs shared",
               f"Seed {seed}, all 8 generators pooled, density on a log scale; vertical lines: the three cutoffs, "
               f"fitted on validation; shared = {SHARED_TEXT}")
        axes_legend(fig, axes[0, 0], ncols=5)
        finish(fig)
        return fig

    return data, draw


def f21_reliability():
    ms = list(dict.fromkeys([by_variant(v) for v in ("retrained_sd14", "u1_r8", "u3")] + [final_model()]))
    seed, edges = SEEDS[0], np.linspace(0, 1, 11)
    rows = []
    for m in ms:
        c = cutoffs()[m.code, seed]
        preds_ = load(m.code, "genimage", "resize", seed)
        y = np.concatenate([d["label"] for d in preds_.values()])
        p = np.concatenate([d["p"] for d in preds_.values()]).astype(np.float64)
        logit = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
        scaled = 1 / (1 + np.exp(-(c["platt_slope"] * logit + c["platt_intercept"])))
        for kind, q in (("raw", p), ("platt", scaled)):
            idx = np.clip(np.digitize(q, edges) - 1, 0, len(edges) - 2)
            for b in range(len(edges) - 1):
                inside = idx == b
                if inside.any():
                    rows.append({"model": m.display, "code": m.code, "kind": kind, "seed": seed, "bin": b,
                                 "mean_p": q[inside].mean(), "share_ai": y[inside].mean(), "n": int(inside.sum())})
    data = pd.DataFrame(rows)
    ece = csv("calibration_test.csv")
    ece = ece[(ece.protocol == "resize") & (ece.rule == "0.5")].groupby("code")[["ece", "ece_platt"]].mean()

    def draw(style):
        fig, axes = new_figure(style, 1, len(ms), height=0.85, sharey=True)
        for ax, m in zip(axes, ms):
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
            for kind, color, name in (("raw", m.color, "raw"), ("platt", AI_GREY, "after Platt scaling")):
                part = data[(data.code == m.code) & (data.kind == kind)]
                e = ece.loc[m.code, "ece" if kind == "raw" else "ece_platt"]
                ax.plot(part["mean_p"], part["share_ai"], marker="o", color=color, linewidth=2,
                        linestyle="-" if kind == "raw" else "--", label=f"{name} (ECE {e:.1f})")
            ax.set_aspect("equal")
            ax.set_title(m.label, loc="left", fontsize="small")
            ax.set_xlabel("mean P(AI) in bin", fontsize="x-small")
            ax.legend(frameon=False, fontsize="xx-small", loc="lower right")
        axes[0].set_ylabel("share of AI images in bin")
        titles(fig, "Calibration: does P(AI) mean what it says?",
               f"Clean GenImage test, seed {seed}, 10 bins; diagonal = perfect calibration; ECE (%) is the mean over "
               f"generators and seeds with 15 bins (ror.calibrate)")
        finish(fig)
        return fig

    return data, draw


def f22_u4_ablation():
    data = csv("final_ablation.csv")
    data = data[(data.generators == "all 8") & data.protocol.isin(["resize", "shared", "matched"])]
    first, steps = data.step.iloc[0].split(" -> ")[0], list(dict.fromkeys(data.step))
    chain = [first] + [s.split(" -> ")[1] for s in steps]
    names = {"u2u3": "Frozen+Aug+Noise\n(Milestone 2)", "u4a1": "+ format-matched\ntraining (A1)",
             "u4a2": "+ consistency loss\n(A2)", "u4f": "+ compression-aware\ngate (U4)"}
    lam = lambda_choice()["lambda"]

    def draw(style):
        fig, ax = new_figure(style, height=1.0)
        x = np.arange(len(chain))
        for protocol in ("resize", "matched", "shared"):
            part = data[data.protocol == protocol].set_index("step").loc[steps]
            values = [part["acc_ref"].iloc[0]] + list(part["acc_other"])
            ax.plot(x, values, color=CONDITION_GREYS[protocol], marker=CONDITION_MARKERS[protocol], markersize=9,
                    linewidth=2, label=LABEL[protocol])
            for k, (_, r) in enumerate(part.iterrows()):
                ax.annotate(f"{r['acc_diff']:+.1f} [{r['acc_diff_lo']:+.1f}, {r['acc_diff_hi']:+.1f}]",
                            (x[k + 1], values[k + 1]), textcoords="offset points", xytext=(6, -14), fontsize="xx-small",
                            color=MUTED)
        labels = [names.get(c, c) for c in chain]
        if "u4a2" in chain and lam == 0:
            labels[chain.index("u4a2")] += f"\nλ = {lam:g} chosen: no change"
        ax.set_xticks(x, labels, fontsize="x-small")
        ax.set_ylabel("Accuracy (%), cutoff 0.5")
        titles(fig, "Building the robust noise branch one part at a time",
               "Frozen CLIP backbone; each step against the one before on the same images, 95% CI in brackets; P(AI) "
               f"averaged over {len(SEEDS)} seeds, mean over 8 generators")
        axes_legend(fig, ax)
        finish(fig)
        return fig

    return data, draw


def f23_lambda_sweep():
    choice = lambda_choice()
    rows = []
    for lam_text in choice["seed0_validation"]:
        lam = float(lam_text)
        log = pd.read_csv(RESULTS / f"trainlog_u4f_cue_lam{lam:g}_seed0.csv").iloc[1:]
        best = log.loc[log["val_acc"].idxmax()]
        rows.append({"lambda": lam, "epoch": int(best["epoch"]), "val_robust_val": best["val_robust_val"] * 100,
                     "val_u2v2": best["val_val_u2v2"] * 100, "val_score": best["val_acc"] * 100,
                     "chosen": lam == choice["lambda"]})
    data = pd.DataFrame(rows)

    def draw(style):
        fig, ax = new_figure(style, height=0.85)
        x = np.arange(len(data))
        parts = [("val_robust_val", "format-matched clean validation", REAL_GREY),
                 ("val_u2v2", "fixed-damage validation", AI_GREY),
                 ("val_score", "mean (the selection score)", UPDATE_COLORS["robust_noise"])]
        for k, (col, name, color) in enumerate(parts):
            xs = x + (k - 1) * 0.26
            ax.bar(xs, data[col], 0.24, color=color, label=name)
            for xi, v in zip(xs, data[col]):
                ax.text(xi, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize="xx-small", color=MUTED)
        ax.set_xticks(x, [f"λ = {v:g}" + ("  (chosen)" if c else "") for v, c in zip(data["lambda"], data["chosen"])])
        lo = np.floor(data[[p[0] for p in parts]].min().min()) - 2
        ax.set_ylim(lo, 100)
        ax.set_ylabel(f"Validation accuracy (%), axis from {lo:.0f}")
        titles(fig, "Choosing the consistency-loss weight λ on validation",
               "U4 (Frozen CLIP backbone, cue gate), seed 0, best epoch of each run; an exact tie on the mean, so the "
               "first value (λ = 0) was kept")
        axes_legend(fig, ax)
        finish(fig)
        return fig

    return data, draw


def f24_gate_vs_damage():
    gates = csv("final_gates.csv")
    wanted = [m for m in (by_variant("u3"), by_variant("u4a1"), by_variant("u4f"), by_variant("u4l")) if m]
    wanted = [m for m in wanted if m.code in set(gates.code)]
    per_seed = gates.groupby(["code", "protocol", "seed"])["mean_gate"].mean()
    data = per_seed.groupby(["code", "protocol"]).agg(["mean", "std"]).reset_index().rename(columns={"std": "sd"})
    data = data[data.code.isin([m.code for m in wanted])]
    data["model"] = data.code.map({m.code: m.display for m in wanted})
    order = [p for _, p, _ in CONDITIONS]

    def draw(style):
        fig, ax = new_figure(style, height=0.9)
        x = np.arange(len(order))
        for m in wanted:
            r = data[data.code == m.code].set_index("protocol").reindex(order)
            ax.plot(x, r["mean"], color=m.color, linestyle=BACKBONE_STYLE[m.backbone]["line"],
                    marker=BACKBONE_STYLE[m.backbone]["marker"], linewidth=3 if m.final else 2, markersize=8,
                    markeredgecolor=SURFACE, label=m.label)
        ax.set_xticks(x, [label for _, _, label in CONDITIONS], fontsize="small")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean gate g (0 = noise branch ignored)")
        titles(fig, "How much each gated model trusts the noise branch",
               f"Mean gate over all test images of 8 generators and {len(SEEDS)} seeds; shared = {SHARED_TEXT}")
        axes_legend(fig, ax)
        finish(fig)
        return fig

    return data, draw


def f28_final_vs_baseline():
    fm, frozen = final_model(), by_variant("retrained_sd14")
    data = metric_rows([frozen, fm], CONDITIONS, ["acc", "auc"])
    base = csv("baseline.csv")
    pub = base[(base.model == "released_progan") & (base.protocol == "resize")]
    data = pd.concat([data, pd.DataFrame([
        {"model": "UnivFD, published weights", "code": "released_progan", "testset": "genimage", "protocol": "resize",
         "metric": metric, "rule": "0.5" if metric == "acc" else "none", "mean": pub[metric].mean(), "sd": np.nan,
         "n_images": 2 * TEST_PER_CLASS * len(GENERATORS)} for metric in ("acc", "auc")])], ignore_index=True)
    order = [p for _, p, _ in CONDITIONS]

    def draw(style):
        fig, axes = new_figure(style, 1, 2, height=0.95, sharey=True)
        x = np.arange(len(order))
        for ax, metric, name in zip(axes, ["acc", "auc"], ["Accuracy (%)", "ROC-AUC (%)"]):
            for k, m in enumerate((frozen, fm)):
                r = data[(data.code == m.code) & (data.metric == metric)].set_index("protocol").loc[order]
                xs = x + (k - 0.5) * 0.38
                ax.bar(xs, r["mean"] - CHANCE, bottom=CHANCE, width=0.36, color=m.color, yerr=r["sd"],
                       hatch=BACKBONE_STYLE[m.backbone]["hatch"], edgecolor=SURFACE, linewidth=0,
                       error_kw={"ecolor": TEXT, "capsize": 2}, label=m.label)
                for xi, v in zip(xs, r["mean"]):
                    ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize="xx-small", color=MUTED)
            pub_v = data[(data.code == "released_progan") & (data.metric == metric)]["mean"].iloc[0]
            ax.scatter([-0.5], [pub_v], marker="D", color=AI_GREY, s=50, zorder=4, label="UnivFD, published (clean only)")
            ax.set_xticks(x, [label for _, _, label in CONDITIONS], fontsize="x-small")
            ax.set_ylim(CHANCE, 102)
            ax.set_title(name + ", axis from 50", loc="left", fontsize="medium")
        titles(fig, "The final model vs the baseline",
               f"Final model chosen on validation only. Mean ± SD of {len(SEEDS)} seeds over 8 generators; ours at the "
               f"validation cutoff, the published head at 0.5; shared = {SHARED_TEXT}")
        axes_legend(fig, axes[0])
        finish(fig)
        return fig

    return data, draw


def f29_selection_rule():
    data = csv("final_selection.csv")
    margin = tie_margin()
    ms = [by_code(c) if c in {m.code for m in models()} else None for c in data.code]
    keep = [m is not None for m in ms]
    data, ms = data[keep].reset_index(drop=True), [m for m in ms if m]

    def draw(style):
        fig, ax = new_figure(style, height=1.1)
        top = data["val_score"].max()
        ax.axvspan(top - margin, top, color=TIE_FILL, zorder=0)
        ax.text(top - margin, -0.9, f" within {margin:g} points: fewer parameters wins", fontsize="xx-small", color=MUTED)
        extra = [(f"   {p / 1e6:.2f} M parameters" if p >= 1e5 else f"   {p:,} parameters") + ("   selected" if s else "")
                 for p, s in zip(data["trainable_parameters"], data["selected"])]
        hbar(ax, ms, data["val_score"].to_numpy(), fmt="{:.2f}", extra=extra, left=np.floor(data["val_score"].min()) - 2)
        ax.set_xlim(np.floor(data["val_score"].min()) - 2, 100.5)
        ax.invert_yaxis()
        ax.set_xlabel("Selection score: mean of clean and fixed-damage validation accuracy (%)")
        titles(fig, "Choosing the final model on validation, with a rule written down before the U4 results",
               f"SD v1.4 validation images, each model at its own clean-validation cutoff, mean of {len(SEEDS)} seeds")
        finish(fig)
        return fig

    return data, draw


# ---------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class FigureSpec:
    id: str
    file: str
    build: object  # () -> (data, draw)
    inputs: list
    models: str = ""  # "ALL" when the figure must contain every model
    used_on: list = field(default_factory=list)
    needs: str = ""  # a missing-input reason makes the figure conditional; empty = always built
    reference: str = ""  # a model every other one is compared with, so it cannot appear in the figure itself


PREDS_ALL = ["preds/", "calibration_cutoffs.csv"]
REGISTRY = [
    FigureSpec("F01", "F01_published_vs_our_head", f01_published_vs_our_head, ["baseline.csv"], "",
               ["slide: why the baseline struggles", "poster"]),
    FigureSpec("F02", "F02_faithfulness", None, ["faithfulness.csv"], "", ["slide: original model"],
               "the Milestone 1 reproduction check (check_faithful / authors_eval) wrote no CSV"),
    FigureSpec("F03", "F03_all_models_clean", f03_all_models_clean, PREDS_ALL, "ALL",
               ["slide: main results", "poster", "website"]),
    FigureSpec("F04", "F04_combination_heatmap", f04_combination_heatmap, PREDS_ALL, "ALL",
               ["slide: all combinations", "poster"]),
    FigureSpec("F05", "F05_factor_grid", f05_factor_grid, PREDS_ALL, "", ["slide: what each update adds"]),
    FigureSpec("F06", "F06_effects_forest", f06_effects_forest, ["analysis_factorial.csv"], "",
               ["slide: combining is not additive"]),
    FigureSpec("F07", "F07_robustness_all", f07_robustness_all, PREDS_ALL, "ALL", ["slide: robustness", "poster"]),
    FigureSpec("F08", "F08_real_fake_all", f08_real_fake_all, PREDS_ALL, "ALL", ["slide: why accuracy drops"]),
    FigureSpec("F09", "F09_per_generator_heatmap", f09_per_generator_heatmap, PREDS_ALL, "ALL",
               ["backup slide", "website"]),
    FigureSpec("F10", "F10_significance_forest", f10_significance_forest, ["final_significance.csv"], "ALL",
               ["slide: evidence", "backup"], reference="retrained_sd14"),
    FigureSpec("F11", "F11_main_table", f11_main_table, PREDS_ALL, "ALL", ["poster", "website", "backup slide"]),
    FigureSpec("F12", "F12_u2_v1_vs_v2", f12_u2_v1_vs_v2, ["u2.csv"], "", ["slide: sharing augmentation"]),
    FigureSpec("F13", "F13_lora_rank_sweep", f13_lora_rank_sweep, ["u1_r4_seed0.csv", "u1_r8_seed0.csv",
                                                                   "u1_r16_seed0.csv"], "", ["slide: LoRA"]),
    FigureSpec("F14", "F14_training_curves", f14_training_curves, ["trainlog_*"], "", ["backup slide"]),
    FigureSpec("F15", "F15_fusion_choice", f15_fusion_choice, ["trainlog_*"], "", ["backup slide"]),
    FigureSpec("F16", "F16_format_audit", f16_format_audit, ["format_audit.csv"], "", ["slide: format shortcut"]),
    FigureSpec("F17", "F17_clean_vs_matched", f17_clean_vs_matched, PREDS_ALL, "ALL",
               ["slide: format shortcut", "poster"]),
    FigureSpec("F18", "F18_blockiness_probe", f18_blockiness_probe, ["format_probe.csv"] + PREDS_ALL, "",
               ["slide: format shortcut"]),
    FigureSpec("F19", "F19_cutoff_rules", f19_cutoff_rules, ["calibration_test.csv"], "ALL", ["slide: model or cutoff"]),
    FigureSpec("F20", "F20_score_shift", f20_score_shift, PREDS_ALL, "", ["slide: model or cutoff"]),
    FigureSpec("F21", "F21_reliability", f21_reliability, PREDS_ALL + ["calibration_test.csv"], "", ["backup slide"]),
    FigureSpec("F22", "F22_u4_ablation", f22_u4_ablation, ["final_ablation.csv", "u4_lambda.json"], "",
               ["slide: our new branch", "poster"]),
    FigureSpec("F23", "F23_lambda_sweep", f23_lambda_sweep, ["u4_lambda.json", "trainlog_u4f_cue_*"], "",
               ["backup slide"]),
    FigureSpec("F24", "F24_gate_vs_damage", f24_gate_vs_damage, ["final_gates.csv"], "", ["slide: our new branch"]),
    FigureSpec("F25", "F25_rrd_all_models", None, ["rrd/"], "ALL", ["slide: real-world test", "poster"],
               "RRDataset phase not run"),
    FigureSpec("F26", "F26_rrd_arms", None, ["rrd/"], "", ["slide: simulated vs real damage"], "RRDataset phase not run"),
    FigureSpec("F27", "F27_rank_agreement", None, ["rrd/"], "ALL", ["slide: simulated vs real damage"],
               "RRDataset phase not run"),
    FigureSpec("F28", "F28_final_vs_baseline", f28_final_vs_baseline, PREDS_ALL + ["baseline.csv", "final_model.json"],
               "", ["slide: conclusion", "poster"]),
    FigureSpec("F29", "F29_selection_rule", f29_selection_rule, ["final_selection.csv"], "ALL",
               ["slide: final model"]),
    FigureSpec("F30", "F30_demo_set", None, ["demo_set.csv"], "", ["poster", "website"],
               "demo/run_demo_set.py has not been run yet"),
]


def spec(fig_id):
    return next(s for s in REGISTRY if s.id == fig_id)


def paths(s):
    return {"slide_png": OUT / "slides" / f"{s.file}.png", "slide_svg": OUT / "slides" / f"{s.file}.svg",
            "poster_png": OUT / "poster" / f"{s.file}.png", "data": OUT / "data" / f"{s.id}.csv"}


def input_stats(s):
    """(newest modification time, total size) of a figure's inputs; directories and globs are expanded."""
    files = []
    for pattern in s.inputs:
        if pattern.endswith("/"):
            files += [p for p in (RESULTS / pattern).rglob("*") if p.is_file()]
        else:
            files += [p for p in RESULTS.glob(pattern) if p.is_file()]
    if not files:
        return None, 0, 0
    return max(p.stat().st_mtime for p in files), sum(p.stat().st_size for p in files), len(files)


def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "ror"], capture_output=True, text=True)
        return out.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


# ---------------------------------------------------------------------------------------------------------------
# Numbers quoted in text, and the claim-by-claim summary
# ---------------------------------------------------------------------------------------------------------------
def build_numbers():
    numbers = {}
    put = numbers.__setitem__
    fm = final_model()
    put("final_model.code", fm.code)
    put("final_model.display", fm.display)
    for m in models():
        put(f"models.{m.key}.code", m.code)
        for testset, protocol, _ in CONDITIONS:
            for metric in ("acc", "auc", "real_acc", "fake_acc"):
                s = summary(m.code, testset, protocol, metric)
                put(f"{testset}.{protocol}.{metric}.{m.key}", round(s["mean"], 2))
                put(f"{testset}.{protocol}.{metric}_sd.{m.key}", round(s["sd"], 2))
            put(f"{testset}.{protocol}.acc_cut05.{m.key}", round(summary(m.code, testset, protocol, "acc", "0.5")["mean"], 2))
    for code, reason in dropped().items():
        put(f"models.{slug(collect.FINAL[code][0])}.left_out", reason)
    sig = csv("final_significance.csv")
    for r in sig[sig.generators == "all 8"].itertuples(index=False):
        k = f"{r.protocol}.{{}}.{slug(r.model)}_vs_frozen_clip"
        for metric in ("acc", "auc"):
            put("delta." + k.format(metric), round(getattr(r, f"{metric}_diff"), 2))
            put("delta." + k.format(metric + "_lo"), round(getattr(r, f"{metric}_diff_lo"), 2))
            put("delta." + k.format(metric + "_hi"), round(getattr(r, f"{metric}_diff_hi"), 2))
        put("delta." + k.format("mcnemar_p"), float(f"{r.mcnemar_p:.3g}"))
    for r in csv("analysis_factorial.csv").itertuples(index=False):
        base = f"effects.{r.protocol}.{r.metric}.{slug(r.effect)}"
        put(base, round(r.estimate, 2))
        put(base + "_lo", round(r.lo, 2))
        put(base + "_hi", round(r.hi, 2))
        put(base + "_ci_excludes_0", bool(r.ci_excludes_0))
    for r in csv("final_ablation.csv").query("generators == 'all 8'").itertuples(index=False):
        base = f"ablation.{slug(r.step)}.{r.protocol}"
        put(base + ".acc_diff", round(r.acc_diff, 2))
        put(base + ".acc_diff_lo", round(r.acc_diff_lo, 2))
        put(base + ".acc_diff_hi", round(r.acc_diff_hi, 2))
        put(base + ".auc_diff", round(r.auc_diff, 2))
    gates = csv("final_gates.csv").groupby(["model", "protocol"])["mean_gate"].mean()
    for (model, protocol), v in gates.items():
        put(f"gate.{protocol}.{slug(model)}", round(v, 3))
    for r in csv("final_selection.csv").itertuples(index=False):
        put(f"params.{slug(r.model)}.trainable", int(r.trainable_parameters))
        put(f"selection.val_score.{slug(r.model)}", round(r.val_score, 2))
    put("selection.tie_margin", tie_margin())
    choice = lambda_choice()
    put("lambda.chosen", choice["lambda"])
    for lam, v in choice["seed0_validation"].items():
        put(f"lambda.seed0_val_score.lam{float(lam):g}", round(v * 100, 2))
    probe = csv("format_probe.csv").groupby("protocol")[["acc", "auc"]].mean()
    for protocol, r in probe.iterrows():
        put(f"format.probe.{protocol}.acc", round(r.acc, 2))
        put(f"format.probe.{protocol}.auc", round(r.auc, 2))
    audit = csv("format_audit.csv")
    for label in ("real", "AI"):
        part = audit[audit.label == label]
        put(f"format.audit.{label.lower()}_jpeg_share", round(part.JPEG.sum() / part.images.sum() * 100, 2))
    put("images.test_per_class_per_generator", TEST_PER_CLASS)
    put("images.damaged_per_class_per_generator", DAMAGED_PER_CLASS)
    put("images.generators", len(GENERATORS))
    put("images.clean_test_total", 2 * TEST_PER_CLASS * len(GENERATORS))
    put("images.damaged_test_total", 2 * DAMAGED_PER_CLASS * len(GENERATORS))
    val = load(models()[0].code, "genimage_val", "resize", SEEDS[0])[TRAIN_GENERATOR]
    put("images.validation_total", int(len(val["label"])))
    put("seeds", len(SEEDS))
    put("shared.scale", SHARED_SCALE)
    put("shared.jpeg_quality", SHARED_QUALITY)
    put("rrd.status", "not run: RRDataset phase skipped")
    put("joint.status", "not run: stretch goal skipped")
    put("runtimes.status", "not recorded by the code; see run_logs/ for training and scoring times")
    return dict(sorted(numbers.items()))


def write_numbers(numbers):
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    lines = ["# Numbers quoted in slides, poster and website", "",
             "Generated by `python -m ror.plots final`; never edit by hand. Accuracy is at each model's validation "
             "cutoff (t_clean) unless the key says `acc_cut05`.", "", "| Key | Value |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in numbers.items()]
    (OUT / "numbers.md").write_text("\n".join(lines) + "\n")


def _paired_acc(code_a, code_b, testset, protocol, rng, n_boot=1000):
    """Accuracy of b minus a at cutoff 0.5 on seed-averaged P(AI), same images; mean over generators, bootstrap CI.

    The same test as ror.analysis.compare, for pairs that file does not hold (it only compares with Frozen CLIP)."""
    points, boots = [], []
    for g in GENERATORS:
        a = [load(code_a, testset, protocol, s)[g] for s in SEEDS]
        b = [load(code_b, testset, protocol, s)[g] for s in SEEDS]
        rows = np.intersect1d(a[0]["row"], b[0]["row"])
        order_a, order_b = np.argsort(a[0]["row"]), np.argsort(b[0]["row"])
        ia = order_a[np.searchsorted(a[0]["row"], rows, sorter=order_a)]
        ib = order_b[np.searchsorted(b[0]["row"], rows, sorter=order_b)]
        y = a[0]["label"][ia]
        right_a = (np.mean([d["p"][ia] for d in a], 0) > 0.5) == y
        right_b = (np.mean([d["p"][ib] for d in b], 0) > 0.5) == y
        diff = right_b.astype(float) - right_a
        points.append(diff.mean())
        boots.append(diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1))
    lo, hi = np.percentile(np.mean(boots, 0) * 100, [2.5, 97.5])
    return np.mean(points) * 100, lo, hi


def claims(numbers):
    """Each claim from the plan (section 1), its pre-set test, the numbers and the verdict."""
    rng = np.random.default_rng(0)
    out = []
    key = lambda v: by_variant(v).key  # noqa: E731

    d = (numbers[f"delta.matched.acc.{key('u3')}_vs_frozen_clip"], numbers[f"delta.matched.acc_lo.{key('u3')}_vs_frozen_clip"],
         numbers[f"delta.matched.acc_hi.{key('u3')}_vs_frozen_clip"])
    out.append(("Noise branch gains on clean images are real, not a format cue",
                "Format-matched test: Frozen CLIP + Noise beats Frozen CLIP by > 2 accuracy points, 95% CI excluding 0",
                f"Frozen CLIP + Noise minus Frozen CLIP, format-matched: {d[0]:+.2f} points [{d[1]:+.2f}, {d[2]:+.2f}]",
                "confirmed" if d[0] > 2 and d[1] > 0 else "not confirmed", "F17, F10"))

    clean, matched = numbers["format.probe.resize.acc"], numbers["format.probe.matched.acc"]
    out.append(("JPEG format alone separates GenImage real from fake",
                "Blockiness-only detector: clean-test accuracy >= 65% and matched-test accuracy about 50%",
                f"Clean {clean:.1f}%, format-matched {matched:.1f}% (AUC {numbers['format.probe.resize.auc']:.1f} and "
                f"{numbers['format.probe.matched.auc']:.1f})",
                "confirmed" if clean >= 65 and abs(matched - CHANCE) <= 5 else "not confirmed", "F18, F16"))

    comp = csv("calibration_compare.csv")
    noise = comp[(comp.model == by_variant("u3").display) & (comp.protocol == "shared") & (comp.rule == "t_shared")].iloc[0]
    out.append(("Frozen CLIP + Noise's shared-image loss comes from the model, not the cutoff",
                "With the damage-aware validation cutoff it is still below Frozen CLIP on shared images (CI excludes 0)",
                f"Frozen CLIP + Noise minus Frozen CLIP, shared, damage-aware cutoffs: {noise.acc_diff:+.2f} points "
                f"[{noise.lo:+.2f}, {noise.hi:+.2f}]",
                "confirmed (model)" if noise.hi < 0 else "not confirmed: a cutoff effect", "F19, F20"))

    lora = comp[(comp.model == by_variant("u1_r8").display) & (comp.protocol == "resize") & (comp.rule == "t_clean")].iloc[0]
    out.append(("LoRA's accuracy loss comes from the cutoff",
                "With the clean-validation cutoff, LoRA CLIP >= Frozen CLIP on clean images",
                f"LoRA CLIP minus Frozen CLIP, clean, clean-validation cutoffs: {lora.acc_diff:+.2f} points "
                f"[{lora.lo:+.2f}, {lora.hi:+.2f}]",
                "confirmed" if lora.acc_diff >= 0 else "not confirmed", "F19, F03"))

    fact = csv("analysis_factorial.csv")
    inter = fact[fact.effect.str.contains(" x ") & fact.ci_excludes_0 & fact.protocol.isin(["resize", "shared", "matched"])]
    listed = "; ".join(f"{r.effect} ({LABEL[r.protocol]}, {r.metric}) {r.estimate:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
                       for r in inter.itertuples(index=False))
    out.append(("Combining updates is not additive", "A two-way interaction has a CI that excludes 0",
                listed or "no interaction CI excludes 0", "confirmed" if len(inter) else "not confirmed", "F06, F05"))

    out.append(("Simulated sharing damage is a valid stand-in for real sharing",
                "RRDataset rank agreement and fine-tuning arms", "RRDataset phase not run", "not tested", "-"))

    for u4, aug, aug_noise in (("u4f", "u2v2", "u2u3"), ("u4l", "u1u2_r8", "full")):
        m = by_variant(u4)
        a = _paired_acc(by_variant(aug).code, m.code, "genimage", "shared", rng)
        b = _paired_acc(by_variant(aug_noise).code, m.code, "genimage", "shared", rng)
        c = (numbers[f"delta.matched.acc.{m.key}_vs_frozen_clip"], numbers[f"delta.matched.acc_lo.{m.key}_vs_frozen_clip"],
             numbers[f"delta.matched.acc_hi.{m.key}_vs_frozen_clip"])
        ok = a[1] > 0 and b[1] > 0 and c[1] > 0
        out.append((f"The robust noise branch survives compression ({m.display})",
                    f"Better than {by_variant(aug).display} and {by_variant(aug_noise).display} on shared images, and "
                    "better than Frozen CLIP on format-matched images (all CIs exclude 0)",
                    f"Shared: {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] vs {by_variant(aug).short}, {b[0]:+.2f} "
                    f"[{b[1]:+.2f}, {b[2]:+.2f}] vs {by_variant(aug_noise).short}; format-matched vs Frozen CLIP "
                    f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] (cutoff 0.5, paired)",
                    "confirmed" if ok else "not confirmed", "F22, F07, F17"))
    return out


SUMMARY_TITLE = "## Claims and verdicts (written by python -m ror.plots final)"


def write_summary(numbers):
    path = RESULTS / "final_summary.md"
    text = path.read_text() if path.exists() else "# Final results summary\n"
    text = text.split(SUMMARY_TITLE)[0].rstrip()
    fm = final_model()
    lines = [SUMMARY_TITLE, "",
             f"Final model (selection rule above, validation only): **{fm.display}** (`{fm.code}`), validation score "
             f"{numbers[f'selection.val_score.{fm.key}']:.2f}.", ""]
    for claim, test, result, verdict, figures in claims(numbers):
        lines += [f"### {claim}", "", f"- Test (fixed before results): {test}", f"- Result: {result}",
                  f"- Verdict: **{verdict}**", f"- Figures: {figures}", ""]
    for code, reason in dropped().items():
        lines.append(f"Note: `{code}` is left out of the figures: {reason}.")
    path.write_text(text + "\n\n" + "\n".join(lines).rstrip() + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Build, check, export
# ---------------------------------------------------------------------------------------------------------------
def render(s, data, draw):
    p = paths(s)
    for folder in ("slides", "poster", "data"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    data.to_csv(p["data"], index=False)
    for style in STYLES:
        with plt.rc_context({"font.size": STYLES[style]["font"]}):
            fig = draw(style)
            if style == "slide":
                fig.savefig(p["slide_png"], dpi=STYLES[style]["dpi"])
                fig.savefig(p["slide_svg"])
            else:
                fig.savefig(p["poster_png"], dpi=STYLES[style]["dpi"])
            plt.close(fig)
    if hasattr(draw, "markdown"):
        (OUT / "data" / f"{s.id}.md").write_text(draw.markdown())


def build(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.csv"
    manifest = pd.read_csv(manifest_path).set_index("id") if manifest_path.exists() else pd.DataFrame()
    commit = git_commit()
    for s in REGISTRY:
        if only and s.id not in only:
            continue
        mtime, size, n_files = input_stats(s)
        row = {"file": s.file, "used_on": "; ".join(s.used_on), "inputs": " ".join(s.inputs), "input_files": n_files,
               "inputs_newest": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)) if mtime else "",
               "inputs_bytes": size, "git_commit": commit, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
               "models": "", "status": "built"}
        if s.build is None or n_files == 0:
            row["status"] = "skipped: " + (s.needs or "inputs missing")
            print(f"{s.id} skipped: {s.needs or 'inputs missing'}")
        else:
            started = time.time()
            data, draw = s.build()
            render(s, data, draw)
            codes = sorted(set(data["code"])) if "code" in data else []
            row["models"] = " ".join(codes)
            print(f"{s.id} {s.file}: {time.time() - started:.1f} s")
        manifest.loc[s.id, list(row)] = list(row.values())
    manifest.index.name = "id"
    manifest.sort_index().to_csv(manifest_path)
    numbers = build_numbers()
    write_numbers(numbers)
    write_summary(numbers)
    print(f"figures, numbers.json and manifest.csv written to {OUT}; claims added to {RESULTS / 'final_summary.md'}")


def _recompute(row):
    """Independent recomputation of one data cell straight from the preds files (no shared helper)."""
    per_seed = []
    for seed in SEEDS:
        t = 0.5
        if row["rule"] in ("t_clean", "t_shared"):
            table = pd.read_csv(RESULTS / "calibration_cutoffs.csv")
            t = table[(table.code == row["code"]) & (table.seed == seed)][row["rule"]].iloc[0]
        saved = np.load(preds_file(row["code"], row["testset"], row["protocol"], seed))
        values = []
        for g in GENERATORS:
            y, p = saved[f"{g}/label"], saved[f"{g}/p"]
            if isinstance(row.get("subset_of"), str):
                keep = np.isin(saved[f"{g}/row"], np.load(preds_file(models()[0].code, "genimage", row["subset_of"],
                                                                     SEEDS[0]))[f"{g}/row"])
                y, p = y[keep], p[keep]
            pred = p > t
            values.append({"acc": (pred == y).mean(), "real_acc": (~pred[y == 0]).mean(), "fake_acc": pred[y == 1].mean(),
                           "auc": roc_auc_score(y, p)}[row["metric"]] * 100)
        per_seed.append(np.mean(values))
    return float(np.mean(per_seed))


def check():
    failures, notes = [], []
    manifest = pd.read_csv(OUT / "manifest.csv").set_index("id") if (OUT / "manifest.csv").exists() else None
    if manifest is None:
        print("FAIL: no manifest; run python -m ror.plots final first")
        raise SystemExit(1)
    every = {m.code for m in models()}
    rng = np.random.default_rng(0)
    for s in REGISTRY:
        status = manifest.loc[s.id, "status"] if s.id in manifest.index else "missing"
        if str(status).startswith("skipped"):
            if s.build is not None and input_stats(s)[2] > 0:
                failures.append(f"{s.id}: skipped but its inputs now exist")
            else:
                notes.append(f"{s.id}: {status}")
            continue
        p = paths(s)
        missing = [k for k, v in p.items() if not v.exists()]
        if missing:  # 1. every file exists
            failures.append(f"{s.id}: missing {', '.join(missing)}")
            continue
        newest_input = input_stats(s)[0]
        if newest_input and newest_input > p["slide_png"].stat().st_mtime:  # 2. newer than its inputs
            failures.append(f"{s.id}: older than its inputs, rebuild it")
        data = pd.read_csv(p["data"])
        if s.models == "ALL":  # 3. contains every model
            present = set(data["code"]) if "code" in data else {by_variant_display(n) for n in data.get("model", [])}
            lost = every - present - {s.reference}
            if lost:
                failures.append(f"{s.id}: missing models {sorted(lost)}")
        recomputable = data[data.get("metric", pd.Series(dtype=str)).isin(["acc", "auc", "real_acc", "fake_acc"])
                            & data["code"].isin(every)] if {"metric", "code", "testset", "rule", "mean"} <= set(data) else []
        if len(recomputable):  # 4. agrees with an independent recomputation, 3 random cells
            for _, row in recomputable.iloc[rng.choice(len(recomputable), min(3, len(recomputable)), replace=False)].iterrows():
                again = _recompute(row)
                if abs(again - row["mean"]) > 0.05:
                    failures.append(f"{s.id}: {row['code']} {row['protocol']} {row['metric']} is {row['mean']:.2f}, "
                                    f"recomputed {again:.2f}")
        else:
            notes.append(f"{s.id}: drawn from a phase module's CSV, no preds cells to recompute")
    numbers = json.loads((OUT / "numbers.json").read_text())
    deck = REPO / "docs" / "deck_numbers.md"  # 5. every key the slides use exists
    if deck.exists():
        for key in re.findall(r"^\|[^|\n]*\|\s*`([a-z0-9_.]+)`\s*\|", deck.read_text(), re.MULTILINE):
            if key not in numbers:
                failures.append(f"docs/deck_numbers.md uses {key}, not in numbers.json")
    else:
        notes.append("docs/deck_numbers.md does not exist yet")
    # 6. no typed-in results outside the style block: any decimal >= 1.5 with two or more decimal places (every
    # accuracy, AUC and difference in points looks like that; layout fractions and size factors do not)
    source = Path(__file__).read_text()
    body = source.split("# Models\n")[1]
    literals = [x for x in re.findall(r"(?<![\w.])\d+\.\d{2,}(?![\w.])", body) if float(x) >= 1.5]
    if literals:
        failures.append(f"number literals outside the style block: {sorted(set(literals))}")
    for note in notes:
        print("note:", note)
    for failure in failures:
        print("FAIL:", failure)
    print("check passed" if not failures else f"check failed: {len(failures)} problem(s)")
    if failures:
        raise SystemExit(1)


def by_variant_display(display):
    return next((m.code for m in models() if m.display == display), display)


def export_web(target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for png in sorted((OUT / "slides").glob("*.png")):
        shutil.copy2(png, target / png.name)
    print(f"{len(list((OUT / 'slides').glob('*.png')))} slide PNGs copied to {target}")


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m ror.plots")
    parser.add_argument("command", choices=["final", "check", "export_web"])
    parser.add_argument("target", nargs="?", default="website/team-specific/resources/images")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "final":
        build(set(args.only) if args.only else None)
    elif args.command == "check":
        check()
    else:
        export_web(args.target)
