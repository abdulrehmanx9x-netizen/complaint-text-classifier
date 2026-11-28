"""Customer review / complaint classification: TF-IDF + logistic regression vs. fine-tuned transformer.

Input CSV needs two columns: `text`, `label` (string or int labels).

Usage:
    python src/train.py --data data/reviews.csv --model distilbert-base-multilingual-cased --epochs 3
    python src/train.py --demo          # offline smoke test with a tiny randomly initialised BERT
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def demo_dataframe(n=1200, seed=0):
    """Synthetic text for a smoke test only (template sentences, NOT real reviews)."""
    rng = np.random.default_rng(seed)
    pos = ["great", "excellent", "love", "fast", "perfect", "happy"]
    neg = ["terrible", "broken", "late", "refund", "awful", "worst"]
    filler = ["the", "product", "service", "delivery", "was", "really", "very", "and", "my", "order"]
    rows = []
    for _ in range(n):
        label = int(rng.integers(0, 2))
        words = list(rng.choice(filler, 6)) + list(rng.choice(pos if label else neg, 2))
        rng.shuffle(words)
        rows.append((" ".join(words), "positive" if label else "negative"))
    return pd.DataFrame(rows, columns=["text", "label"])


def build_demo_model(texts, n_labels):
    """Tiny word-level tokenizer + tiny BERT so the pipeline can be tested without internet."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]")
    cfg = BertConfig(vocab_size=tok.get_vocab_size(), hidden_size=64, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=128, num_labels=n_labels, max_position_embeddings=64)
    return fast, BertForSequenceClassification(cfg)


def encode(tokenizer, texts, max_len):
    enc = tokenizer(list(texts), truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def predict(model, loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for ids, mask, _ in loader:
            preds += model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu().tolist()
    return np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", default="distilbert-base-multilingual-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    if not args.demo and not args.data:
        raise SystemExit("Provide --data path/to/reviews.csv or use --demo")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    df = demo_dataframe() if args.demo else pd.read_csv(args.data)[["text", "label"]].dropna()
    labels = sorted(df["label"].unique().tolist(), key=str)
    l2i = {l: i for i, l in enumerate(labels)}
    df["y"] = df["label"].map(l2i)
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=args.seed)
    train_df, val_df = train_test_split(train_df, test_size=0.125, stratify=train_df["y"], random_state=args.seed)

    results = {}

    # ---- Baseline: TF-IDF + logistic regression
    base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))
    base.fit(train_df["text"], train_df["y"])
    bp = base.predict(test_df["text"])
    results["tfidf_logreg"] = {"accuracy": float(accuracy_score(test_df["y"], bp)),
                               "macro_f1": float(f1_score(test_df["y"], bp, average="macro"))}

    # ---- Transformer fine-tuning
    if args.demo:
        tokenizer, model = build_demo_model(train_df["text"].tolist(), len(labels))
        max_len, lr = 16, 1e-3
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels))
        max_len, lr = args.max_len, args.lr
    model.to(device)

    def loader(d, shuffle):
        ids, mask = encode(tokenizer, d["text"], max_len)
        return DataLoader(TensorDataset(ids, mask, torch.tensor(d["y"].values)), batch_size=args.batch, shuffle=shuffle)

    tr_dl, va_dl, te_dl = loader(train_df, True), loader(val_df, False), loader(test_df, False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(tr_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    best_f1, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        for ids, mask, yb in tr_dl:
            opt.zero_grad()
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=yb.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        vp = predict(model, va_dl, device)
        vf1 = f1_score(val_df["y"], vp, average="macro")
        print(f"epoch {ep + 1} val_macro_f1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1, best_state = vf1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    tp = predict(model, te_dl, device)
    results["transformer"] = {"accuracy": float(accuracy_score(test_df["y"], tp)),
                              "macro_f1": float(f1_score(test_df["y"], tp, average="macro"))}
    report = classification_report(test_df["y"], tp, target_names=[str(l) for l in labels], output_dict=True, zero_division=0)

    meta = {"data": "synthetic-demo" if args.demo else args.data, "model": "tiny-random-bert" if args.demo else args.model,
            "n_train": len(train_df), "n_test": len(test_df), "labels": [str(l) for l in labels], "epochs": args.epochs}
    out = {"meta": meta, "results": results, "transformer_per_class": report}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"meta": meta, "results": results}, indent=2))


if __name__ == "__main__":
    main()
