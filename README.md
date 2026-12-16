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

- Source: Google Quick, Draw! simplified drawings (recognized examples).
- 10 classes: bicycle, airplane, house, cat, tree, car, clock, sun, pizza, basketball.
- 50,000 drawings total, 5,000 per class.
- Split by drawing ID before generating partial examples: 35,000 train, 7,500 validation, 7,500 test.

## Method

Drawings are represented as ordered vector strokes. Completion is measured as the fraction of total within-stroke pen-path length retained from the beginning of the drawing. Partial drawings preserve the original coordinate frame.

Both models use ImageNet-pretrained MobileNetV2, 128x128 grayscale renderings copied into three channels, ImageNet normalization, AdamW, learning rate 1e-3, batch size 128, cosine learning-rate schedule, and six epochs.

The baseline sees only complete training drawings. The prefix-trained model sees a randomly sampled completion between 10% and 100% on each training access.

Evaluation uses 12 completion levels from 10% through 100%, with top-1, top-3, per-class accuracy, and confusion matrices.

## Repository Contents

- `early_sketch_recognition.ipynb`: Main notebook containing data download, preprocessing, rendering, model training, evaluation, visualizations, and a demo.
- `results/`: Plots, CSV metrics, JSON results, demo drawings, and trained checkpoints.

## Run the Notebook

Open the notebook in Google Colab or Jupyter. A GPU is recommended.

1. Open `early_sketch_recognition.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Select **Runtime → Run all**.

The notebook downloads the Quick, Draw! data, trains both models, evaluates their performance, and generates outputs in the `results/` directory.

The supplied results directory contains the completed seed-0 experiment outputs, so the notebook does not need to be rerun just to inspect the reported metrics.

For a quick test, set `N_PER_CLASS = 300` and `EPOCHS = 1` in the first code cell. The main experiment settings, including categories, dataset size, epochs, and random seed, can also be adjusted there.

The notebook can also run locally on a laptop using Apple's MPS GPU or the CPU, although training may take longer.

## Demo

The **End-to-end demo** cell displays held-out test drawings at 25%, 50%, 75%, and 100% completion and shows predictions and confidence scores from both models.

## Results Files

- `accuracy_vs_completion.png`: Top-1 and top-3 accuracy across completion levels.
- `per_class_accuracy.png`: Per-class accuracy at selected completion levels.
- `confusion_25.png`: Baseline and prefix-trained confusion matrices at 25%.
- `training_curves.png`: Training loss and validation accuracy.
- `accuracy_by_completion.csv` and `results.json`: Numerical results.

## Reproducibility and Limitations

The dataset split is performed by drawing ID before prefix generation to avoid leakage between complete and partial versions of the same drawing.

The main experiment uses seed 0. An additional three-seed experiment was conducted at 25%, 50%, 75%, and 100% completion to check whether the main performance trends were consistent. The project uses one model architecture, so results may differ with other architectures.

Only recognized Quick, Draw! examples are included.

## Credits

- Google Quick, Draw! dataset: https://github.com/googlecreativelab/quickdraw-dataset
- MobileNetV2: Sandler et al. (2018). The project notebook contains implementation details and references.
