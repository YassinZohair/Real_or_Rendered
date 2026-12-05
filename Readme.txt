REAL OR RENDERED?
Detecting AI-generated images that generalize to unseen generators and survive real-world processing

CSCE 4604 Advanced Machine Learning, The American University in Cairo, Fall 2026
Team: Yassin Zohair, Fady Morcos, Karim Atalla
Code: https://github.com/YassinZohair/Real_or_Rendered


1. WHAT THIS PROJECT DOES
-------------------------
Given an image, decide whether a camera took it or an AI image generator made it, including images from generators
the model never saw in training and images that were compressed and shared online.

Baseline: UnivFD (Ojha et al., CVPR 2023), a frozen CLIP ViT-L/14 image encoder with one trainable linear layer,
reproduced and retrained on GenImage (Stable Diffusion v1.4 training images, tested on all 8 GenImage generators).

Our updates:
  U1  LoRA CLIP       low-rank adapters inside CLIP's attention layers (0.26% of its weights)
  U2  Sharing Aug     training images re-saved in one file format and damaged like a sharing app
  U3  Noise branch    a small CNN on fixed and learned high-pass filters of a 128 px crop at native resolution
  U4  Robust Noise    U3 rebuilt to survive compression: format-matched training, a consistency loss and a gate
                      that reads three compression cues

Final model (chosen on validation data only): LoRA CLIP + Sharing Aug + Robust Noise (model code u4l).
Against the reproduced baseline on the same test images (paired, cutoff 0.5): +4.0 accuracy points and +7.9 AUC
on clean images, +2.8 and +6.7 on shared images, +1.0 and +4.3 on format-matched images.


2. WHAT IS SUBMITTED
--------------------
  Real_or_Rendered (repository)     all code, the two notebooks, the demo, this file
  real_or_rendered_weights.zip      every trained checkpoint (104 MB), see section 6
  Data                              links only (GenImage is about 655 GB), see section 5


3. REPOSITORY LAYOUT
--------------------
  notebooks/baseline.ipynb   Milestones 1 and 2: baseline reproduction, U1, U2, U3 and their combinations
  notebooks/final.ipynb      Final delivery: format-shortcut check, all 8 combinations, cutoffs and
                             calibration, U4, every figure and number, the demo
  ror/                       the Python package (one module per step, each with its commands in its docstring)
    config.py                all paths and settings
    data.py                  GenImage download and reading (Hugging Face Arrow mirror)
    views.py, degrade.py     preprocessing and every kind of image damage
    features.py, head.py, baseline.py        frozen CLIP features, linear head, baseline runs
    lora.py, u1.py           U1 (LoRA)
    u2.py                    U2 (sharing augmentation)
    noise.py, patches.py, u3.py              U3 (noise branch, native-resolution crops)
    cues.py, robust.py       U4 (compression cues, robust fusion, lambda sweep)
    zoo.py, evalx.py, preds.py               every model under one interface, scoring, prediction files
    format_check.py          format audit and the blockiness-only detector
    calibrate.py             validation cutoffs, calibration, final-model selection rule
    analysis.py, final_analysis.py           paired significance tests, effects table, ablation, tables
    plots.py, plots_m2.py, plots_final.py    figures (python -m ror.plots final builds every final figure)
    predict.py               score single images with any trained model
    check_faithful.py        checks our cached pipeline against the UnivFD authors' model
  scripts/
    authors_eval.sh          runs the UnivFD authors' code, unmodified, on their test set
    m2_runs.sh               every Milestone 2 run in order
    final_runs.sh            every final-delivery run in order
  demo/                      the demo app (app.py) and its scripts
  docs/deck_numbers.md       list of numbers.json keys used in the slides (checked by ror.plots check)
  requirements.txt           packages for training and evaluation
  requirements-demo.txt      the demo's extra package (Gradio)


4. REQUIREMENTS AND INSTALLATION
--------------------------------
Hardware: every training run used a free Google Colab runtime with one NVIDIA Tesla T4 (15 GB), 2 CPU cores,
Python 3.13. Inference and the demo also run on an Apple Silicon Mac (MPS) or on a CPU.

Packages (requirements.txt): torch, torchvision, numpy, pandas, matplotlib, pyarrow, scikit-learn, scikit-image,
scipy, opencv-python-headless, huggingface_hub, tqdm, ftfy, regex, gdown, setuptools<81.
setuptools must stay below 81: the UnivFD CLIP code imports pkg_resources, which setuptools 81 removed.
The demo also needs gradio (requirements-demo.txt).

Versions tested:
  Google Colab (training and evaluation): the default Colab runtime of November-December 2026, Python 3.13,
    with requirements.txt installed on top.
  Local Mac (demo and inference): Python 3.11.18, torch 2.15.0, torchvision 0.29.2, numpy 2.4.6, pandas 3.1.0,
    matplotlib 3.11.2, pyarrow 26.0.0, scikit-learn 1.9.1, scikit-image 0.26.0, scipy 1.17.1,
    opencv-python-headless 5.0.0, huggingface_hub 2.3.0, Pillow 13.0.0, setuptools 80.10.2, gradio 6.33.0.

4.1 On Google Colab (the way every result was produced)
  1. Open notebooks/baseline.ipynb in Colab (the "Open in Colab" badge, or File > Open notebook > GitHub).
  2. Runtime > Change runtime type > T4 GPU.
  3. Run the setup cells. They mount Google Drive, clone this repository and the UnivFD repository into /content,
     and install requirements.txt. Results go to MyDrive/aml_real_or_rendered/ on Google Drive.
  4. Run the remaining sections in order; then do the same with notebooks/final.ipynb.

4.2 On your own machine
     git clone https://github.com/YassinZohair/Real_or_Rendered
     git clone https://github.com/WisconsinAIVision/UniversalFakeDetect
     cd Real_or_Rendered
     python -m venv .venv && source .venv/bin/activate      (or a conda environment)
     pip install -r requirements.txt -r requirements-demo.txt
  The code uses Colab paths by default. Elsewhere, set these environment variables:
     ROR_OUT       folder for results/, checkpoints/, features/ (default /content/drive/MyDrive/aml_real_or_rendered)
     ROR_UNIVFD    the cloned UniversalFakeDetect folder (default /content/UniversalFakeDetect)
     ROR_DATA      where GenImage is downloaded (default /content/data)
     ROR_PATCHES   where 128 px crops are cached (default /content/patches)
  Optional: ROR_DEVICE (cuda, mps or cpu; picked automatically), ROR_TRAIN_SHARDS (6 = the 10,505 training images
  every model used), ROR_SMOKE=1 (run every command on a tiny sample, outputs go to ROR_OUT/smoke).


5. DATA
-------
GenImage (Zhu et al., NeurIPS 2023): real ImageNet photos and AI images of the same classes from 8 generators.
  Hugging Face mirror used here: https://huggingface.co/datasets/nebula/GenImage-arrow
  Original dataset:              https://github.com/GenImage-Dataset/GenImage

The code downloads exactly what was used (python -m ror.data, about 28.5 GB, no account needed):
  - training: 6 of the 189 Stable Diffusion v1.4 training shards = 10,505 images
    (9,455 for training, 1,050 held out for validation, split by image);
  - testing: the official test split of all 8 generators. From it, 2,000 real + 2,000 AI images per generator are
    drawn at random with a fixed seed (32,000 images), and a nested 1,000 + 1,000 subset per generator for the
    damaged and format-matched tests. The sample is therefore fully reproducible from the code.

UnivFD authors' test set (only for the Milestone 1 reproduction check): downloaded by scripts/authors_eval.sh from
the link in the UnivFD repository, https://github.com/WisconsinAIVision/UniversalFakeDetect

Not used: RRDataset (https://zenodo.org/records/14963880) was planned as a real-world test but was not run.


6. MODEL WEIGHTS
----------------
real_or_rendered_weights.zip (104 MB) holds every checkpoint we trained, 3 seeds per model (53 files), plus the
three small files the demo and ror/predict.py need (validation cutoffs, the selected model, the chosen lambda).
WEIGHTS_README.txt inside the zip maps every file to its model.

To use them, unzip anywhere and set ROR_OUT to the unzipped folder:
     export ROR_OUT=/path/to/real_or_rendered_weights
     export ROR_UNIVFD=/path/to/UniversalFakeDetect
     python -m ror.predict photo.jpg --model u4l

CLIP ViT-L/14 is not included: the UnivFD code downloads it automatically from OpenAI (about 890 MB) the first time.
The UnivFD authors' released linear head is in their repository (pretrained_weights/fc_weights.pth).


7. REPRODUCING THE RESULTS
--------------------------
Run notebooks/baseline.ipynb, then notebooks/final.ipynb, on a Colab T4. Every step skips work already saved on
Drive, so after a disconnect re-run the same cell. The 128 px crops live on the runtime's own disk and are rebuilt
in each new session (about 45 minutes).

Milestones 1 and 2 (baseline.ipynb)
  bash scripts/authors_eval.sh              UnivFD authors' code on their test set (reproduction check)
  python -m ror.data                        GenImage download
  python -m ror.features baseline           frozen CLIP features, cached once
  python -m ror.check_faithful              our cached pipeline against the authors' model
  python -m ror.baseline                    baseline results            -> results/baseline.csv
  python -m ror.features u2 ; python -m ror.u2                          -> results/u2.csv
  python -m ror.u1 train ...                LoRA rank sweep and 3 seeds -> results/u1_*.csv
  python -m ror.patches ; python -m ror.u3 train ...                    -> results/u3_*.csv
  bash scripts/m2_runs.sh                   all Milestone 2 runs in order
  python -m ror.analysis ; python -m ror.plots m2                       Milestone 2 tests and figures

Final delivery (final.ipynb, or bash scripts/final_runs.sh for all of it; about 7 hours on a T4)
  python -m ror.format_check firstlook|audit|probe   JPEG-vs-PNG shortcut -> results/format_*.csv
  python -m ror.u3 train --variant u2u3|u1u3 ...     the two missing combinations
  python -m ror.evalx matched|genimage_val           format-matched test, validation scores
  python -m ror.calibrate rule                       writes the final-model rule before any U4 result
  python -m ror.calibrate fit                        cutoffs, calibration, final model -> results/calibration_*.csv,
                                                     results/final_selection.csv, results/final_model.json
  python -m ror.robust features ; python -m ror.robust all     U4: lambda sweep, A1, A2, u4f, u4l
  python -m ror.evalx genimage|matched|genimage_val --only u4a1 u4a2 u4f u4l
  python -m ror.final_analysis                       final tables -> results/final_*.csv, analysis_factorial.csv
  python -m ror.plots final                          every figure, numbers.json, manifest, claim verdicts
                                                     -> results/figures/final/, results/final_summary.md
  python -m ror.plots check                          must pass: figures complete, current and consistent

Every figure and number in the slides, poster, website and report is produced by "python -m ror.plots final"
from the saved predictions; numbers quoted in text come from results/figures/final/numbers.json.


8. DEMO
-------
A web app (Gradio) that shows Frozen CLIP and the final model side by side on any image: P(AI), the verdict at each
model's validation cutoff, a confidence phrase, the 128 px crop the noise branch reads with its high-frequency
residual, the gate and the compression cues, and a "Simulate sharing" button (half size, then JPEG 75, exactly the
shared test condition).

  Locally (weights from section 6):
     export ROR_OUT=/path/to/real_or_rendered_weights ROR_UNIVFD=/path/to/UniversalFakeDetect
     python demo/app.py                 then open http://localhost:7860
  On Colab (after the setup cells of final.ipynb): section 8 of final.ipynb, which starts the app with a public link.

  python demo/run_demo_set.py           scores every image in demo/images/ and saves the table the app shows;
                                        run with --check before a live demo: it must report no differences
  python demo/check_parity.py           confirms the demo scores images exactly like the tests did
                                        (largest difference 0.0034 on 40 GenImage test images)
  python -m ror.predict a.jpg b.png --model u4l      command-line scoring with any model code


9. NOTES AND LIMITATIONS
------------------------
- All sharing damage is simulated; the real-world test on RRDataset was not run.
- Every model was trained on 10,505 SD v1.4 images, fewer than the 44,000 first planned.
- The consistency-loss weight tied on validation, so lambda = 0 was kept and that part of U4 is untested.
- Accuracy depends on the decision cutoff. The final main table uses each model's cutoff fitted on validation
  data; significance tests use 0.5; ROC-AUC does not depend on the cutoff.


10. REFERENCES
--------------
UnivFD: U. Ojha, Y. Li, Y. J. Lee. Towards Universal Fake Image Detectors that Generalize Across Generative
  Models. CVPR 2023. Code (MIT licence): https://github.com/WisconsinAIVision/UniversalFakeDetect
CLIP: A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
LoRA: E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
GenImage: M. Zhu et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. NeurIPS 2023.
AIDE: S. Yan et al. A Sanity Check for AI-generated Image Detection. ICLR 2025.
SRM: J. Fridrich, J. Kodovsky. Rich Models for Steganalysis of Digital Images. IEEE TIFS 2012.
Format bias: P. Grommelt et al. Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets. 2024.
