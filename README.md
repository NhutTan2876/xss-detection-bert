# XSS Detection with BERT + MLP

A multi-layer Cross-Site Scripting (XSS) detection project combining **fast static Regex signature rules (Layer 1)** with a **fine-tuned BERT (`bert-base-uncased`) + MLP classifier (Layer 2)** implemented in TensorFlow / `tf_keras`.

> **Note on excluded files:** Raw XSS payload datasets (`xss.txt`, `*.csv`) and trained model weights (`*.keras`) are intentionally excluded via `.gitignore` to keep this repository lightweight and safe.

## Architecture

1. **Layer 1 — Static Signature Filter (`xss_rules.py`):**
   Catches obvious XSS patterns (`<script>...</script>`, `javascript:`, `onload=`, `onerror=`, `<svg`, `alert(`, `confirm(`, `prompt(`) with negligible latency.
2. **Layer 2 — Contextual Deep Learning (`train_model.py`):**
   Uses a frozen `bert-base-uncased` encoder (`MAX_LEN=200`) with `GlobalAveragePooling1D` and an MLP head (`Dense(64, relu) -> Dropout -> Dense(1, sigmoid)`) trained with balanced class weights to distinguish malicious payloads from benign text containing sensitive keywords.
3. **Interactive Demo (`app.py`, `demo_phase_1.py`, `demo_phase_2.py`):**
   Combines Layer-1 signatures with Layer-2 AI probability thresholds in a Streamlit dashboard (optionally calling Gemini via the `GEMINI_API_KEY` environment variable or password input — no API keys are stored in code).

## Dataset Sources (Not Committed)

- Kaggle: *Cross-site Scripting (XSS) Dataset for Deep Learning* — Syed Saqlain Hussain (2023)
- GitHub: [`fawaz2015/XSS-dataset`](https://github.com/fawaz2015/XSS-dataset) — F. Al-Haidari (2020)
- Balanced dataset scale: **>28,000 samples** (`1:1` malicious/benign), `MAX_LEN = 200 tokens`.

## Evaluation Results

From the project report (`Test Set = 2,000 samples`: `1,000 Clean` / `1,000 XSS`):

- **Accuracy:** `95.60%`
- **Confusion Matrix:** `TN = 912`, `TP = 1,000`, `FN = 0`, `FP = 88`
- **False Positive Rate (FPR):** `8.8%`

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Clean (Benign) | 1.00 | 0.91 | 0.95 |
| XSS (Malicious) | 0.92 | 1.00 | 0.96 |

## Project Structure

```text
xss-detection-bert/
├── xss_rules.py          # Standalone Layer-1 Regex signature checks
├── prepare_dataset.py    # Dataset balancing & optional synthetic benign generation
├── train_model.py        # BERT + MLP training script (tf_keras)
├── batch_predict.py      # Batch inference script
├── app.py                # Streamlit interactive demo
├── demo_phase_1.py       # CLI batch scan demo
├── demo_phase_2.py       # CLI hybrid signature + AI demo
├── debug_model.py        # Model loading diagnostic helper
├── tests/
│   └── test_rules.py     # Offline pytest tests for Layer-1 Regex rules
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt

# Run offline Layer-1 signature unit tests
pytest -v

# Optional: prepare dataset (reads GEMINI_API_KEY from environment)
python prepare_dataset.py

# Train BERT + MLP model
python train_model.py

# Run Streamlit demo (requires trained bert_xss_model.keras)
streamlit run app.py
```

## Security & Bug Fix Notes

- Fixed `app.py` calling undefined `load_ai()` → updated to `load_ai_system()`.
- All scripts avoid hardcoded credentials (`prepare_dataset.py` uses `os.getenv("GEMINI_API_KEY")` and `app.py` uses a masked password input).
