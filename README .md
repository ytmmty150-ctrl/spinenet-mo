# SpineNet-MO

A multi-objective neural architecture search framework based on NSGA-III for osteoporosis risk stratification from DEXA spine images.

## Description

SpineNet-MO automates the design of a deep network for three-class osteoporosis risk stratification (Normal / Osteopenia / Osteoporosis). NSGA-III optimises three objectives at the same time:

| Objective | Meaning | Definition |
|-----------|---------|------------|
| `f1` | Predictive accuracy | Cross-entropy loss |
| `f2` | Computational cost | FLOPs of a 224x224x1 forward pass |
| `f3` | Clinical alignment | KL divergence between the predicted risk distribution and a fixed logistic-regression reference built from clinical risk factors |

The search space contains Ghost convolutions (GhostConv) and Efficient Channel Attention (ECA). The final architecture is chosen from the Pareto front as the one with the highest AUC that satisfies the deployment thresholds (`f2 <= 2.0` GFLOPs, `f3 <= 0.05` nats).

## Main Features

- Multi-objective architecture search using NSGA-III.
- Automated CNN architecture generation.
- Clinical-data integration.
- Model training and evaluation.
- Grad-CAM-based visual interpretation.
- Computational efficiency analysis.
- Ablation and seed-sensitivity experiments.
- Baseline comparisons and cross-domain evaluation.
- Statistical analysis and figure generation.

## Dataset Information

Two public datasets are used. Neither is redistributed in this repository.

| Dataset | Use | Source |
|---------|-----|--------|
| Osteoporosis DEXA Scans Images of Spine (1,952 images: 703 Normal, 586 Osteopenia, 663 Osteoporosis; Nishtar Medical Hospital, Multan, Pakistan, Oct-Dec 2020) | Search, training, evaluation | https://data.mendeley.com/datasets/9c2tz2xfyv/1 |
| Knee X-ray Osteoporosis Database (1,650 images, same three classes) | Cross-domain transfer experiment | https://data.mendeley.com/datasets/fxjm8fb6mw/2 |

The spine dataset is split by stratified, image-level sampling into 1,366 training, 226 validation and 360 test images (seed 42). The knee dataset is split 70 / 15 / 15.

## Data Structure

```text
data/
├── dexa/
│   ├── Normal/
│   ├── Osteopenia/
│   └── Osteoporosis/
├── clinical.csv
└── knee/
    ├── Normal/
    ├── Osteopenia/
    └── Osteoporosis/
```

## Code Information

```text
spinenet_mo/
├── cli.py              command-line entry point
├── config.py, utils.py configuration loading and helpers
├── data/               dataset index, stratified splits, clinical reference model
├── search/             search space, genome encoding, objectives, FLOPs/params, NSGA-III
├── models/             SpineNet-MO blocks (GhostConv, ECA), network builder, baselines
├── training/           training loop
├── evaluation/         metrics, confidence intervals, McNemar test, efficiency, Grad-CAM
├── experiments/        search, training, ablation, seeds, baselines, cross-domain, figures
└── viz/                plotting helpers
configs/default.yaml    all hyper-parameters
scripts/run_all.sh      runs the complete pipeline
tests/                  unit tests (pytest tests)
```

## Requirements

- Python >= 3.9
- Libraries (see `requirements.txt`): numpy, scipy, pandas, scikit-learn, matplotlib, pillow, pyyaml, torch, torchvision, pytest
- A CUDA GPU is recommended. The reported experiments used one NVIDIA Tesla V100 (32 GB).

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m spinenet_mo.cli prepare
python -m spinenet_mo.cli search
python -m spinenet_mo.cli train
python -m spinenet_mo.cli evaluate
python -m spinenet_mo.cli efficiency
python -m spinenet_mo.cli ablation
python -m spinenet_mo.cli seeds
python -m spinenet_mo.cli baselines
python -m spinenet_mo.cli crossdomain
python -m spinenet_mo.cli gradcam
python -m spinenet_mo.cli figures
```

To run the complete pipeline:

```bash
bash scripts/run_all.sh
```

Configuration settings can be adjusted in `configs/default.yaml`.

## Usage Instructions

1. Download the two datasets (links above) and arrange them as shown in *Data Structure*; place `clinical.csv` in `data/` and point `data.clinical_csv` in `configs/default.yaml` to it.
2. Run the commands in *Run* in the order listed, or run `scripts/run_all.sh`.
3. Each command reproduces an item of the manuscript:

| Command | Manuscript item |
|---------|-----------------|
| `prepare` | Stratified split (Section 4.1) |
| `search` | NSGA-III search (Section 3.4, Figs. 3-4) |
| `train` | Fine-tuning of the selected architecture (Section 4.2) |
| `evaluate` | Test metrics (Table 4, Fig. 8) |
| `efficiency` | Parameters, FLOPs, latency (Table 6) |
| `ablation` | Ablation study (Table 7) |
| `seeds` | Seed sensitivity (Table 3) |
| `baselines` | Baseline comparison (Tables 5-6) |
| `crossdomain` | Knee-radiograph transfer (Table 8) |
| `gradcam` | Grad-CAM maps (Fig. 9) |
| `figures` | Figures |

## Output

Results are saved in:

```text
runs/spinenet_mo/
```

The output directory contains architecture-search results, the selected model, evaluation metrics, experiment results, and generated figures.

## Methodology

1. **Preprocessing.** Images are resized to 224x224 (single channel) with per-image intensity normalisation and optional ROI masks for L1-L4. Training augmentation: horizontal flip, rotation within +/-15 degrees, scaling in [0.85, 1.15]. A class-frequency-weighted cross-entropy loss is used.
2. **Search.** Architectures are encoded as fixed-length integer vectors (4 macro-blocks). NSGA-III uses population 20, mating pool 10, 25 generations, crossover probability 0.6, mutation probability 1/d and 28 Das-Dennis reference points; each candidate is trained for 25 epochs, and the search is repeated in three independent runs.
3. **Selection.** The model with the highest AUC that satisfies `f2 <= 2.0` GFLOPs and `f3 <= 0.05` nats is selected from the first Pareto front.
4. **Final training.** The selected architecture is fine-tuned for 140 epochs (AdamW, cosine annealing, weight decay 5e-4, batch size 32). The test split is never used for search, selection or fine-tuning.
5. **Evaluation.** Accuracy, per-class sensitivity, specificity, precision, F1 and one-vs-rest AUC (macro-averaged), Wilson and Hanley-McNeil 95% confidence intervals, McNemar's test, parameter count, FLOPs, latency, ablations, five-seed sensitivity, Grad-CAM and knee-radiograph transfer.

See Sections 3 and 4 of the manuscript for the full description and the justification of the metrics.

## Citations

If you use this code, please cite the manuscript:

```bibtex
@article{spinenetmo,
  title   = {A Multi-Objective Neural Architecture Search Framework for Osteoporosis Risk Stratification from Dual-Energy X-Ray Absorptiometry Spine Images},
  author  = {KHaled, Zaid and Ying, Xu and Al-Habib, Mohammed and Wani, Mudasir Ahmad and Ibrahim, Mandour Mohamed and Shakil, Kashish Ara and Asim, Muhammad},
  journal = {PeerJ Computer Science},
  note    = {Under review}
}
```

Datasets:

- Nishtar Medical Hospital. Osteoporosis DEXA scans images of spine. Mendeley Data, 2021. https://data.mendeley.com/datasets/9c2tz2xfyv/1
- Knee X-ray osteoporosis database. Mendeley Data, 2021. https://data.mendeley.com/datasets/fxjm8fb6mw/2

## License

MIT

## Contribution Guidelines

Contributions are welcome. Please open an issue to discuss a change, then submit a pull request that includes tests (`pytest tests`) and keeps `configs/default.yaml` consistent with the manuscript.
