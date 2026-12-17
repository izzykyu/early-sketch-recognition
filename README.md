# Early Sketch Recognition: How Much of a Drawing Does a Model Need?

This project studies whether training a sketch classifier on incomplete drawings improves recognition before a drawing is finished.

## Main Result

A MobileNetV2 trained with randomly truncated drawing prefixes substantially outperforms a baseline trained only on completed drawings at early completion levels.

The following results show the main experiment (seed 0):

| Completion | Baseline top-1 | Prefix-trained top-1 |
|---:|---:|---:|
| 10% | 22.9% | 60.0% |
| 20% | 27.9% | 71.6% |
| 25% | 36.1% | 75.0% |
| 30% | 42.2% | 76.9% |
| 40% | 49.5% | 80.8% |
| 50% | 57.8% | 89.1% |
| 60% | 71.3% | 94.0% |
| 70% | 83.7% | 96.4% |
| 75% | 88.6% | 96.3% |
| 80% | 93.0% | 96.7% |
| 90% | 97.6% | 97.4% |
| 100% | 98.7% | 97.2% |

At 25% completion, top-1 accuracy improves by 38.9 percentage points (36.1% to 75.0%). The prefix-trained model first exceeds 80% top-1 accuracy at 40% completion, compared with 70% for the baseline. At 100%, the baseline is ahead by 1.5 percentage points.

## Dataset

- **Source:** Google Quick, Draw! simplified drawings (recognized examples).
- **10 classes:** bicycle, airplane, house, cat, tree, car, clock, sun, pizza, basketball.
- **50,000 drawings total:** 5,000 per class.
- **Split by drawing ID before generating partial examples:** 35,000 train, 7,500 validation, 7,500 test.

## Method

Drawings are represented as ordered vector strokes. Completion is measured as the fraction of total within-stroke pen-path length retained from the beginning of the drawing. Partial drawings preserve the original coordinate frame.

Both models use ImageNet-pretrained MobileNetV2, 128x128 grayscale renderings copied into three channels, ImageNet normalization, AdamW, learning rate 1e-3, batch size 128, cosine learning-rate schedule, and six epochs.

The baseline sees only complete training drawings. The prefix-trained model sees a randomly sampled completion between 10% and 100% on each training access.

Evaluation uses 12 completion levels from 10% through 100%, with top-1, top-3, per-class accuracy, and confusion matrices.

## Repository Contents

- `early_sketch_recognition.ipynb`: Main notebook (seed 0) containing data download, preprocessing, rendering, model training, evaluation, visualizations, and a demo.
- `early_sketch_recognition_3_seeds.ipynb`: The same pipeline run with three random seeds (0, 1, and 2) as a robustness check. The saved notebook keeps its printed output, including the per-seed test accuracies and the mean ± standard deviation table.
- `results/`: Outputs of the main seed-0 run (plots, CSV metrics, JSON results, demo drawings, and trained checkpoints).
- `app/`: Prototype interactive web app (Flask) used in the presentation video. Includes the seed-0 checkpoints and its own README.

The output files of the three-seed run (plots, JSON, checkpoints) are not included in this repository; the three-seed results are reported below and in the saved output of its notebook. Both notebooks write to a folder named `results/` by default, so running one will overwrite the other's output.

## Run the Main Notebook

Open `early_sketch_recognition.ipynb` in Google Colab or Jupyter. A GPU is recommended.

1. Open `early_sketch_recognition.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Select **Runtime → Run all**.

The notebook downloads the Quick, Draw! data, trains both models (about 13 minutes on a T4), evaluates their performance, and generates outputs in the `results/` directory.

The supplied `results/` directory contains the completed seed-0 experiment outputs, so the notebook does not need to be rerun just to inspect the reported metrics.

For a quick test, set `N_PER_CLASS = 300` and `EPOCHS = 1` in the first code cell. The main experiment settings, including categories, dataset size, epochs, and random seeds, can also be adjusted there.

The notebook can also run locally on a laptop using Apple's MPS GPU or the CPU, although training may take longer.

## Additional Three-Seed Experiment

The main experiment uses seed 0. A separate robustness experiment trains both models with three random seeds (0, 1, and 2) on the same data split. The notebook evaluates all 12 completion levels; the accompanying report summarizes four of them (25%, 50%, 75%, and 100%).

To reproduce this experiment:

1. Open `early_sketch_recognition_3_seeds.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Select **Runtime → Run all**.

This takes about 40 minutes on a T4 (six models).

Test top-1 accuracy, mean ± sample standard deviation (n−1) over three seeds:

| Completion | Baseline top-1 | Prefix-trained top-1 |
|---:|---:|---:|
| 25% | 37.8 ± 1.2% | 75.0 ± 0.1% |
| 50% | 58.8 ± 1.3% | 88.8 ± 0.3% |
| 75% | 89.4 ± 1.7% | 96.5 ± 0.2% |
| 100% | 98.8 ± 0.1% | 97.2 ± 0.2% |

Per-seed test top-1 accuracy (%):

| Completion | Baseline (seeds 0 / 1 / 2) | Prefix-trained (seeds 0 / 1 / 2) |
|---:|---:|---:|
| 25% | 37.69 / 39.07 / 36.65 | 74.99 / 75.05 / 74.87 |
| 50% | 58.29 / 57.75 / 60.27 | 89.00 / 88.45 / 89.00 |
| 75% | 87.59 / 89.67 / 90.92 | 96.52 / 96.75 / 96.32 |
| 100% | 98.75 / 98.69 / 98.83 | 97.09 / 97.44 / 97.12 |

Notes:

- The notebook itself prints the population standard deviation (`np.std`), so the ± values it prints are slightly smaller than those in the table above, which use the sample standard deviation.
- Seed 0 in this run gives slightly different numbers than the main run (for example 37.7% versus 36.1% for the baseline at 25%), most likely because of GPU nondeterminism. This experiment is a separate robustness check, not a replication of the main run's exact numbers.

## Demo

The **End-to-end demo** cell in the main notebook displays held-out test drawings at 25%, 50%, 75%, and 100% completion and shows predictions and confidence scores from both models.

## Interactive App (Prototype)

The `app/` folder contains a small Flask web app for trying both trained models on new drawings. You draw on a canvas, use a slider to choose a completion level (10% to 100%) that reveals the first part of your strokes in drawing order, and click **Compare models** to see each model's top three predictions with confidence scores. It uses the same pen-path-length truncation and 128x128 rendering as the notebook, and loads the seed-0 checkpoints without retraining.

To run it:

```bash
cd app
python -m venv .venv
source .venv/bin/activate        # macOS/Linux; on Windows use .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. This is a demonstration prototype, not part of the experimental results. The classifier always predicts one of the ten trained categories, so unrelated drawings still receive one of those labels.

## Results Files

The `results/` folder (main seed-0 run) contains:

- `accuracy_vs_completion.png`: Top-1 and top-3 accuracy across completion levels.
- `per_class_accuracy.png`: Per-class accuracy at selected completion levels.
- `confusion_25.png`: Baseline and prefix-trained confusion matrices at 25%.
- `training_curves.png`: Training loss and validation accuracy.
- `accuracy_by_completion.csv` and `results.json`: Numerical results.

## Reproducibility and Limitations

The dataset split is performed by drawing ID before prefix generation to avoid leakage between complete and partial versions of the same drawing.

The main experiment uses one random seed (seed 0). The additional three-seed experiment checks whether the main trends hold across random initializations.

The dataset consists of the first 5,000 recognized drawings encountered in each category's source file, rather than a random sample from the entire category. Therefore, the results may be affected by the order of examples in the original files.

The project uses one model architecture, so results may differ with other architectures. Only recognized Quick, Draw! examples are included, and the experiment covers ten categories rather than the full dataset.

## Data and Credits

- The Quick, Draw! Dataset, Google, CC BY 4.0: https://github.com/googlecreativelab/quickdraw-dataset
- MobileNetV2: Sandler et al., 2018 (torchvision implementation and ImageNet weights).
