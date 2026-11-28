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
Run on the Hugging Face dataset [`community-datasets/roman_urdu`](https://huggingface.co/datasets/community-datasets/roman_urdu) (Roman Urdu sentiment: Positive / Negative / Neutral). After dropping empty rows: 20,116 sentences (Neutral 8,816, Positive 6,013, Negative 5,287). Split: 14,080 train / 2,012 val / 4,024 test (stratified). `distilbert-base-multilingual-cased`, 3 epochs, T4 GPU, seed 42.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.652 | 0.649 |
| Fine-tuned DistilBERT (multilingual) | 0.664 | 0.653 |

**Takeaways**
- The transformer beats the TF-IDF baseline only slightly (+1.2 points accuracy, +0.4 macro-F1), a gain too small to justify its cost on its own.
- Roman Urdu is written informally with inconsistent spelling, and this multilingual model was not pre-trained on Romanized Urdu. That limits what fine-tuning can recover.
- Likely next steps: a model with better Roman Urdu coverage (e.g. `xlm-roberta-base`), more epochs, text normalization, and error analysis on the Neutral class.

## Ideas to extend
Error analysis on misclassified examples, a FastAPI endpoint, a Streamlit/Hugging Face Space demo, class-imbalance handling.

## Tech
Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas.
