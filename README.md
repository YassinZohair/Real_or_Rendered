# Real or Rendered?

Detecting AI-generated images that generalize to unseen generators and survive real-world processing.
Course project for Advanced Machine Learning (CSCE 4604), The American University in Cairo, Fall 2026.
Team: Yassin Zohair, Fady Morcos, Karim Atalla.

**Project website:** https://raw.githack.com/YassinZohair/Real_or_Rendered/main/website/team-specific/index.html
**Full installation and reproduction guide:** [`Readme.txt`](Readme.txt)

## What it does

Given an image, the model outputs P(AI), the probability that the image is AI-generated, and a verdict at a cutoff
chosen on validation data. The hard part is images from generators the model never saw in training, and images that
were compressed and shared online.

- **Baseline:** UnivFD (Ojha et al., CVPR 2023): frozen CLIP ViT-L/14 plus one trainable linear layer, reproduced and
  retrained on GenImage (Stable Diffusion v1.4 training images, tested on all 8 GenImage generators).
- **U1, LoRA CLIP:** low-rank adapters inside CLIP's attention layers (0.26% of its weights).
- **U2, Sharing Aug:** training images saved in one file format and damaged the way sharing apps damage them.
- **U3, Noise branch:** a small CNN on high-pass filtered 128 px crops at the image's original resolution, fused with CLIP.
- **U4, Robust Noise branch:** U3 rebuilt to survive compression: format-matched training data, a consistency loss and a
  gate that reads three compression cues.

All 8 combinations of U1 to U3 and the U4 models were trained with 3 seeds each. The final model, chosen on validation
data only, is **LoRA CLIP + Sharing Aug + Robust Noise** (`u4l`).

## Results

Final model against the reproduced baseline on the same test images (paired, 3 seeds, cutoff 0.5; all significant):

| Test condition | Accuracy | ROC-AUC |
|---|---|---|
| Clean | 79.0% vs 75.1% (+4.0) | 91.2 vs 83.2 (+7.9) |
| Shared (half size, then JPEG 75) | 72.7% vs 70.1% (+2.8) | 84.7 vs 78.3 (+6.7) |
| Format-matched (real and AI saved the same way) | +1.0 | +4.3 |

## Repository

| Path | Contents |
|---|---|
| `notebooks/baseline.ipynb` | Milestones 1 and 2: baseline reproduction, U1, U2, U3 and their combinations |
| `notebooks/final.ipynb` | Final delivery: format-shortcut check, all 8 combinations, cutoffs and calibration, U4, figures, demo |
| `ror/` | The Python package; each module lists its commands in its docstring |
| `scripts/` | `authors_eval.sh`, `m2_runs.sh`, `final_runs.sh`: every run in order |
| `demo/` | The demo app (`app.py`), its images, and the scripts that check it |
| `website/team-specific/` | The project web page (course template) |
| `Readme.txt` | Requirements, installation, data and weights, reproduction steps |

## Quick start

On Google Colab (T4 GPU), open `notebooks/baseline.ipynb` and then `notebooks/final.ipynb` and run the cells in order.
Locally:

```bash
git clone https://github.com/YassinZohair/Real_or_Rendered
git clone https://github.com/WisconsinAIVision/UniversalFakeDetect
cd Real_or_Rendered
pip install -r requirements.txt -r requirements-demo.txt
export ROR_OUT=/path/to/real_or_rendered_weights ROR_UNIVFD=../UniversalFakeDetect
python demo/app.py            # then open http://localhost:7860
```

## Data and weights

- **Data:** GenImage (Zhu et al., NeurIPS 2023) via the Hugging Face mirror
  https://huggingface.co/datasets/nebula/GenImage-arrow (original: https://github.com/GenImage-Dataset/GenImage).
  `python -m ror.data` downloads exactly the 6 SD v1.4 training shards (10,505 images) and the test split we used.
- **Weights:** `real_or_rendered_weights.zip` (submitted separately, 104 MB): every trained checkpoint, 3 seeds per
  model. CLIP ViT-L/14 is downloaded automatically by the UnivFD code.

## References

Ojha et al., UnivFD, CVPR 2023 · Radford et al., CLIP, ICML 2021 · Hu et al., LoRA, ICLR 2022 ·
Zhu et al., GenImage, NeurIPS 2023 · Yan et al., AIDE, ICLR 2025 · Grommelt et al., Fake or JPEG?, 2024.
