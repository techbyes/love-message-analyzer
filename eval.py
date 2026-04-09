import argparse
import json

from transformers import pipeline

FALLBACK_TEST_SET = [
    ("I love you so much, you make me happier every day.", 1),
    ("You are the worst thing that ever happened to me.", 0),
    ("I can't stop thinking about you, you're wonderful.", 1),
    ("I don't like you anymore.", 0),
    ("Being with you is the best part of my life.", 1),
    ("You broke my heart and left me alone.", 0),
    ("I appreciate your kindness and everything you do.", 1),
    ("I'm tired of your lies.", 0),
    ("Every moment with you feels special.", 1),
    ("This relationship has ruined me.", 0),
]


def normalize_label(label: str) -> int:
    """Map model labels to binary class ids."""
    if label is None:
        return 0
    l = label.upper()
    if "POS" in l or "4" in l or "5" in l or l == "LABEL_1":
        return 1
    return 0


def compute_metrics(gold, pred):
    """Compute binary classification metrics and confusion counts."""
    tp = fp = tn = fn = 0
    for g, p in zip(gold, pred):
        if g == 1:
            if p == 1:
                tp += 1
            else:
                fn += 1
        else:
            if p == 1:
                fp += 1
            else:
                tn += 1

    total = max(tp + tn + fp + fn, 1)
    acc = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max((precision + recall), 1e-12)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": total,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate sentiment model on benchmark validation data.")
    parser.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument(
        "--dataset",
        choices=["fallback", "sst2"],
        default="fallback",
        help="Use fallback by default for reliability; choose sst2 when environment supports datasets.",
    )
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--output", default="metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Using model: {args.model}")
    classifier = pipeline("sentiment-analysis", model=args.model)

    try:
        if args.dataset == "sst2":
            from datasets import load_dataset

            sst2 = load_dataset("glue", "sst2", split="validation")
            sample_count = min(args.max_samples, len(sst2))
            sst2 = sst2.select(range(sample_count))
            texts = list(sst2["sentence"])
            gold = list(sst2["label"])
            dataset_name = "glue/sst2 validation"
        else:
            raise RuntimeError("Fallback dataset selected")
    except Exception as e:
        print(f"Using built-in fallback test set: {e}")
        sample_count = min(args.max_samples, len(FALLBACK_TEST_SET))
        fallback = FALLBACK_TEST_SET[:sample_count]
        texts = [x[0] for x in fallback]
        gold = [x[1] for x in fallback]
        dataset_name = "built-in fallback test set"

    raw_preds = classifier(texts, truncation=True)
    preds = [normalize_label(r.get("label")) for r in raw_preds]

    metrics = compute_metrics(gold, preds)

    rows = []
    for text, g, p in zip(texts, gold, preds):
        rows.append(
            {
                "text": text,
                "gold": "POSITIVE" if g == 1 else "NEGATIVE",
                "pred": "POSITIVE" if p == 1 else "NEGATIVE",
            }
        )

    payload = {
        "model": args.model,
        "dataset": dataset_name,
        "sample_count": sample_count,
        "metrics": metrics,
        "predictions_preview": rows[:20],
    }

    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
