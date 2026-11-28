# Customer Review / Complaint Classifier: Transformers vs. TF-IDF

Fine-tunes a multilingual transformer to classify customer reviews or complaints (sentiment or issue category) and compares it to a TF-IDF + logistic regression baseline.

**Why this matters:** support and e-commerce teams triage thousands of messages. A classifier routes complaints faster and surfaces unhappy customers. The baseline tells you whether the transformer's extra cost is justified.

## Approach
- Stratified train/val/test split (70/10/20) from a CSV with `text,label`.
- Baseline: TF-IDF (1-2 grams) + class-weighted logistic regression.
- Model: Hugging Face `distilbert-base-multilingual-cased` (swap in `xlm-roberta-base` for stronger results), fine-tuned with AdamW, linear warmup/decay and the best epoch chosen by validation macro-F1.
- Metrics: accuracy, macro-F1, per-class report.

## Data
Any labelled CSV with `text` and `label` columns. Good options: a Roman Urdu or Urdu sentiment dataset from Kaggle/Hugging Face (search "Roman Urdu sentiment"), or English Amazon/Yelp reviews as a fallback. Place it at `data/reviews.csv`.

## Run
```bash
pip install -r requirements.txt
python train.py --data data/reviews.csv --model distilbert-base-multilingual-cased --epochs 3
python train.py --demo      # offline smoke test with a tiny random BERT (not a benchmark)
```

## Results
> Fill in after running on the real dataset (from `reports/results.json`).

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | | |
| Fine-tuned transformer | | |

## Ideas to extend
Error analysis on misclassified examples, a FastAPI endpoint, a Streamlit/Hugging Face Space demo, class-imbalance handling.

## Tech
Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas.
