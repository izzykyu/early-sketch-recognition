# Early Sketch Recognition Demo

Interactive comparison of two MobileNetV2 models trained for the project:

- **Baseline:** trained on completed drawings.
- **Prefix-trained:** trained on randomly truncated drawings, with completion sampled from 10% to 100%.

The app lets you draw, choose a completion percentage, and compare each model's top-three predictions. It uses ordered pen-path-length truncation and the same 128x128 grayscale-to-RGB preprocessing as the notebook. It loads saved checkpoints and does not retrain.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate      # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860 while the app is running.

## Model and evaluation context

The included checkpoints are from the 50,000-drawing experiment: 5,000 recognized drawings per class across 10 classes, split by drawing ID into 35,000 training, 7,500 validation, and 7,500 test drawings. The reported test results use one training seed (seed 0). User-created sketches in this app are an illustrative demo, not part of the held-out test set.

The classifier always predicts one of the 10 trained classes. It does not include out-of-distribution detection, so unrelated drawings may still receive one of those labels.

## Credits

Google Quick, Draw! dataset (CC BY 4.0): https://github.com/googlecreativelab/quickdraw-dataset. MobileNetV2: Sandler et al. (2018).
