"""U4: a noise branch trained to survive compression. Three parts added to U3, one at a time.

A. Format-matched training: every image gets one JPEG pass at a real image's quality, then JPEG 95, then U2 v2's
   sharing damage, so neither JPEG artefacts nor double compression say anything about the label.
B. Consistency: each step sees a clean and a damaged crop of the same image. The damaged crop's noise features
   are pulled towards the clean ones: L = BCE(clean) + BCE(damaged) + lambda * (1 - cos(f(damaged), sg(f(clean)))).
C. Compression-aware gate: the gate also sees three fixed measurements of how damaged the crop is (ror.cues).
   Training is format-matched, so they say nothing about the label; they can only say when to trust the noise.

    python -m ror.patches robust     training pairs (runtime disk); ror.patches matched for the validation crops
    python -m ror.robust features    CLIP features of the format-matched training images
    python -m ror.robust all         lambda sweep, then every run (skips finished ones)

As in U3 the noise head and gate start at zero, so training starts from exactly the model being extended
(B+U2 for u4f, B+U1+U2 for u4l), and each step pairs random copies of the CLIP features with random crops.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from ror import data, patches, zoo
from ror.config import CHECKPOINTS, FEATURE_DIM, FEATURES, RESULTS, SAMPLE_SEED, SEEDS, TRAIN_GENERATOR
from ror.cues import CompressionCues
from ror.data import train_val_split
from ror.device import DEVICE, autocast
from ror.evalx import positions
from ror.features import Job, cache, feature_path, load_univfd
from ror.noise import NOISE_DIM, NoiseCNN
from ror.u3 import BATCH_SIZE, EPOCHS, HEAD_LR, NOISE_LR, WEIGHT_DECAY, adapted_train_features

TAG = "_robust"
VIEWS = {"robust_aug": 4, "robust_val": 1, "val_u2v2": 1}
VAL_VIEWS = ["robust_val", "val_u2v2"]  # format-matched clean, and damaged
LAMBDAS = [0.0, 0.5, 1.0]
N_CUE_FIT = 2048


class RobustFusion(nn.Module):
    """logit = clip_head(clip) + g * noise_head(noise), g = sigmoid(w . [clip; noise; cues] + b).

    gate "plain" leaves the cues out, "cue" uses them. Returns (logits, gate, cues).
    """

    def __init__(self, clip_head_state, gate):
        super().__init__()
        self.gate_type = gate
        self.clip_head = nn.Linear(FEATURE_DIM, 1)
        self.clip_head.load_state_dict(clip_head_state)
        self.noise = NoiseCNN()
        self.noise_head = nn.Linear(NOISE_DIM, 1)
        self.cues = CompressionCues()
        self.gate = nn.Linear(FEATURE_DIM + NOISE_DIM + (3 if gate == "cue" else 0), 1)
        for layer in (self.noise_head, self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, clip_features, crops):
        return self.full(clip_features, crops)[:3]

    def full(self, clip_features, crops):
        noise = self.noise(crops)
        cues = self.cues(crops)
        inputs = [clip_features, noise.to(clip_features.dtype)]
        if self.gate_type == "cue":
            inputs.append(cues.to(clip_features.dtype))
        g = torch.sigmoid(self.gate(torch.cat(inputs, 1))).squeeze(1)
        logits = self.clip_head(clip_features).squeeze(1) + g * self.noise_head(noise).squeeze(1)
        return logits, g, cues, noise

    def param_groups(self):
        new = [p for name, p in self.named_parameters() if not name.startswith("clip_head")]
        return [
            {"params": new, "lr": NOISE_LR, "weight_decay": WEIGHT_DECAY},
            {"params": self.clip_head.parameters(), "lr": HEAD_LR, "weight_decay": 0.0},
        ]


def lora_run(backbone, seed):
    return f"{backbone}_seed{seed}"


def features():
    FEATURES.mkdir(parents=True, exist_ok=True)
    if not feature_path("train", TRAIN_GENERATOR, TAG).exists():
        torch.manual_seed(SAMPLE_SEED)
        cache(load_univfd(), Job("train", [TRAIN_GENERATOR], VIEWS, None, TAG), TRAIN_GENERATOR)
    for seed in SEEDS:
        adapted_train_features(lora_run("u1u2_r8", seed), VIEWS, TAG)


def load_training(backbone, seed):
    tag = TAG if backbone is None else f"_{lora_run(backbone, seed)}{TAG}"
    with np.load(feature_path("train", TRAIN_GENERATOR, tag)) as saved:
        clip = {k: saved[k] for k in saved.files}
    rows, pairs = patches.load("train", TRAIN_GENERATOR, TAG, "robust")
    assert (rows == clip["row"]).all(), "CLIP features and crops hold different training images"
    train_idx, val_idx = train_val_split(len(rows))
    labels = torch.as_tensor(clip["label"]).float()
    val_rows = np.sort(rows[val_idx])
    val_pos = positions(rows, val_rows)
    val = {}
    for view in VAL_VIEWS:
        crop_rows, crops = patches.load("train", TRAIN_GENERATOR, "_val", view)
        assert (crop_rows == val_rows).all(), "validation crops hold different images"
        val[view] = (clip[view][val_pos], np.asarray(crops), labels[val_pos].numpy())
    train_idx = np.sort(train_idx)  # reading the memory-mapped crops in order is much faster
    return (torch.as_tensor(clip["robust_aug"][train_idx]), torch.as_tensor(np.asarray(pairs[train_idx])),
            labels[train_idx]), val


def starting_head(backbone, seed):
    if backbone is None:
        return torch.load(CHECKPOINTS / f"u2v2_seed{seed}.pth", map_location="cpu")
    return torch.load(CHECKPOINTS / f"{lora_run(backbone, seed)}.pt", map_location="cpu", weights_only=False)["head"]


@torch.no_grad()
def val_accuracy(model, val):
    model.eval()
    out = {}
    for view, (clip, crops, labels) in val.items():
        correct = 0
        for start in range(0, len(labels), 256):
            c = torch.as_tensor(clip[start : start + 256]).float().to(DEVICE)
            x = torch.from_numpy(np.array(crops[start : start + 256])).to(DEVICE)
            with autocast():
                logits = model(c, x)[0]
            correct += ((logits.float().cpu().numpy() > 0) == (labels[start : start + 256] > 0.5)).sum()
        out[view] = correct / len(labels)
    return out


def train(backbone, gate, lam, seed, sets):
    run = zoo.u4_name(backbone, gate, lam)
    path = CHECKPOINTS / f"{run}_seed{seed}.pt"
    if path.exists():
        print(f"{run} seed {seed}: trained already")
        return
    torch.manual_seed(seed)
    (clip, pairs, labels), val = sets
    model = RobustFusion(starting_head(backbone, seed), gate).to(DEVICE)
    fit_rows = torch.randperm(len(pairs))[:N_CUE_FIT]
    model.cues.fit([pairs[b, i % 4, i % 2].to(DEVICE) for i, b in enumerate(fit_rows.split(256))])

    steps_per_epoch = len(labels) // BATCH_SIZE
    total = EPOCHS * steps_per_epoch
    optimizer = torch.optim.AdamW(model.param_groups())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    bce = nn.BCEWithLogitsLoss()

    def record(epoch, losses):
        acc = val_accuracy(model, val)
        row = {"epoch": epoch} | losses | {f"val_{k}": v for k, v in acc.items()}
        row["val_acc"] = float(np.mean(list(acc.values())))
        log.append(row)
        print(f"{run} seed {seed} epoch {epoch}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "epoch"))
        return row["val_acc"]

    log, best = [], None
    record(0, {"loss_clean": float("nan"), "loss_damaged": float("nan"), "loss_consistency": float("nan")})
    for epoch in range(1, EPOCHS + 1):
        model.train()
        totals = []
        order = torch.randperm(len(labels))[: steps_per_epoch * BATCH_SIZE]
        for batch in tqdm(order.split(BATCH_SIZE), desc=f"epoch {epoch}", leave=False):
            n = len(batch)
            pair = pairs[batch, torch.randint(pairs.shape[1], (n,))].to(DEVICE)  # [n, 2, 3, P, P]
            c = torch.cat([clip[batch, torch.randint(clip.shape[1], (n,))] for _ in range(2)]).to(DEVICE)
            y = labels[batch].to(DEVICE)
            with autocast():
                logits, _, _, noise = model.full(c, torch.cat([pair[:, 0], pair[:, 1]]))
            logits, noise = logits.float(), noise.float()
            clean, damaged = bce(logits[:n], y), bce(logits[n:], y)
            consistency = (1 - F.cosine_similarity(noise[n:], noise[:n].detach(), dim=1)).mean()
            loss = clean + damaged + lam * consistency
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            totals.append([clean.item(), damaged.item(), consistency.item()])
        acc = record(epoch, dict(zip(["loss_clean", "loss_damaged", "loss_consistency"], np.mean(totals, 0).tolist())))
        if best is None or acc > best["val_acc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {"val_acc": acc, "epoch": epoch, "state": state}

    print(f"{run} seed {seed}: kept epoch {best['epoch']} (val acc {best['val_acc']:.4f})")
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(RESULTS / f"trainlog_{run}_seed{seed}.csv", index=False)
    tmp = path.with_suffix(".tmp")
    torch.save({"gate": gate, "lambda": lam, "backbone": backbone, "seed": seed} | best, tmp)
    tmp.replace(path)


def choose_lambda():
    """The lambda with the best seed-0 validation score (mean of the two validation views). Never test results."""
    scores = {}
    for lam in LAMBDAS:
        log = pd.read_csv(RESULTS / f"trainlog_{zoo.u4_name(None, 'cue', lam)}_seed0.csv")
        scores[lam] = float(log["val_acc"].iloc[1:].max())
    best = max(scores, key=scores.get)
    zoo.LAMBDA_FILE.write_text(json.dumps({"lambda": best, "seed0_validation": {str(k): v for k, v in scores.items()}}))
    print(f"lambda chosen on validation: {best} from {scores}")
    return best


def run_all():
    frozen_sets = load_training(None, 0)  # frozen CLIP: the same data for every seed
    for lam in LAMBDAS:
        train(None, "cue", lam, 0, frozen_sets)
    lam = choose_lambda()
    for seed in SEEDS:
        train(None, "plain", 0.0, seed, frozen_sets)  # A1
        train(None, "plain", lam, seed, frozen_sets)  # A2
        train(None, "cue", lam, seed, frozen_sets)  # u4f
    del frozen_sets
    for seed in SEEDS:
        if not (CHECKPOINTS / f"{zoo.u4_name('u1u2_r8', 'cue', lam)}_seed{seed}.pt").exists():
            train("u1u2_r8", "cue", lam, seed, load_training("u1u2_r8", seed))  # u4l


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["features", "all"])
    {"features": features, "all": run_all}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
