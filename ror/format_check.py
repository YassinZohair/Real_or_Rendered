"""Does anything exploit JPEG vs PNG? Real GenImage images are JPEG, most fakes are not.

    python -m ror.format_check firstlook   real and fake accuracy of the noise models under light JPEG (no compute)
    python -m ror.format_check audit       format, size and JPEG quality of every image, read from the raw bytes
    python -m ror.format_check probe       a one-number detector that only measures JPEG block edges
"""
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from ror import data, patches
from ror.config import FORMAT_AUDIT, GENERATORS, RESULTS, TRAIN_GENERATOR
from ror.cues import EPS, blockiness
from ror.data import REAL
from ror.device import DEVICE
from ror.metrics import score

HEADER_BYTES = 65536
# The JPEG standard's luminance table (Annex K); its scaled sums identify the quality setting.
LUMINANCE = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def _table_sums():
    q = np.arange(1, 101)
    scale = np.where(q < 50, 5000 / q, 200 - 2 * q)
    return np.clip((LUMINANCE[None] * scale[:, None] + 50) // 100, 1, 255).sum(1)


TABLE_SUMS = _table_sums()


def jpeg_quality(quantization):
    """The quality whose standard table has the nearest sum (the order of the entries does not matter)."""
    return int(np.abs(TABLE_SUMS - sum(quantization[0])).argmin()) + 1


def inspect(buffer):
    """(format, width, height, JPEG quality or NaN) from the file header, without decoding the pixels."""
    raw = memoryview(buffer)
    head = bytes(raw[:HEADER_BYTES])
    kind = "JPEG" if head[:2] == b"\xff\xd8" else "PNG" if head[:4] == b"\x89PNG" else "other"
    try:
        img = Image.open(BytesIO(head))
    except OSError:  # a very long header, e.g. embedded metadata
        img = Image.open(BytesIO(bytes(raw)))
    return kind, *img.size, jpeg_quality(img.quantization) if kind == "JPEG" else np.nan


def audit():
    rows, real_qualities = [], []
    for split, generators in [("train", [TRAIN_GENERATOR]), ("test", GENERATORS)]:
        for generator in generators:
            labels, _ = data.read_index(split, generator)
            images = data.open_table(data.shard_paths(split, generator)).column("image")
            selected = data.select_rows(labels)  # every row (a few in smoke mode)
            found = pd.DataFrame([inspect(images[int(i)].as_buffer()) for i in selected],
                                 columns=["format", "width", "height", "quality"])
            found["label"] = labels[selected]
            if split == "test":
                real_qualities.append(found.loc[(found.label == REAL) & (found.format == "JPEG"), "quality"])
            for label, part in found.groupby("label"):
                short_side = part[["width", "height"]].min(axis=1)
                rows.append(
                    {"split": split, "generator": generator, "label": "real" if label == REAL else "AI", "images": len(part)}
                    | {f: int((part.format == f).sum()) for f in ("JPEG", "PNG", "other")}
                    | {f"short_side_q{q}": short_side.quantile(q / 100) for q in (5, 50, 95)}
                    | {f"quality_q{q}": part.quality.quantile(q / 100) for q in (5, 50, 95)}
                )
            print(f"{split} {generator}: {len(found)} images", flush=True)
    FORMAT_AUDIT.mkdir(parents=True, exist_ok=True)
    np.save(FORMAT_AUDIT / "real_jpeg_qualities.npy", np.concatenate(real_qualities).astype(np.int64))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "format_audit.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(1).to_string(index=False))


@torch.no_grad()
def log_blockiness(crops, batch_size=256):
    chunks = [blockiness(torch.from_numpy(np.array(crops[i : i + batch_size])).to(DEVICE)).cpu()
              for i in range(0, len(crops), batch_size)]
    return np.log(torch.cat(chunks).numpy() + EPS)


def _labels(split, generator, rows):
    return data.read_index(split, generator)[0][rows]


def probe():
    """Logistic regression on log blockiness, fitted on the SD v1.4 training crops, tested clean and matched."""
    rows, crops = patches.load("train", TRAIN_GENERATOR, "_u3", "clean")
    train_idx = np.sort(data.train_val_split(len(rows))[0])
    x = log_blockiness(crops[train_idx])
    classifier = LogisticRegression(C=1e6).fit(x[:, None], _labels("train", TRAIN_GENERATOR, rows[train_idx]))
    out, probs = [], {}
    for generator in GENERATORS:
        for tag, view, protocol in [("", "clean", "resize"), ("_matched", "matched", "matched")]:
            rows, crops = patches.load("test", generator, tag, view)
            labels = _labels("test", generator, rows)
            p = classifier.predict_proba(log_blockiness(crops)[:, None])[:, 1]
            out.append({"generator": generator, "protocol": protocol} | score(labels, p))
            probs |= {f"{generator}/{protocol}": p, f"{generator}/{protocol}_label": labels, f"{generator}/{protocol}_row": rows}
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "format_probe.csv", index=False)
    np.savez(RESULTS / "probs_format_probe.npz", **probs)
    print(f"coefficient {classifier.coef_[0, 0]:.3f}, intercept {classifier.intercept_[0]:.3f}")
    print(table.round(1).to_string(index=False))
    print(table.groupby("protocol", sort=False)[["acc", "real_acc", "fake_acc", "auc"]].mean().round(2).to_string())


def firstlook():
    from ror import collect

    r = collect.results(both_fusions=True)
    r = r[r.protocol.isin(["resize", "jpeg95", "jpeg75"])]
    table = r.groupby(["model", "protocol"], sort=False)[["acc", "real_acc", "fake_acc", "auc"]].mean()
    table.round(2).to_csv(RESULTS / "format_firstlook.csv")
    print(table.round(2).to_string())


if __name__ == "__main__":
    {"audit": audit, "probe": probe, "firstlook": firstlook}[sys.argv[1]]()
