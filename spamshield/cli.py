"""Command-line interface: train, classify, inspect and serve."""

from __future__ import annotations

import argparse
import json
import sys

from .inference import ModelUnavailableError, get_classifier
from .train import DATA_PATH, METRICS_PATH, MODEL_PATH
from .train import main as train_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spamshield",
        description="SpamShield — explainable SMS spam detection toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train, compare and save models")
    train.add_argument("--data", default=str(DATA_PATH))
    train.add_argument("--model", default=str(MODEL_PATH))
    train.add_argument("--metrics", default=str(METRICS_PATH))
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--min-df", type=int, default=2)
    train.add_argument("--no-download", action="store_true")

    predict = subparsers.add_parser("predict", help="Classify a single message")
    predict.add_argument("message")
    predict.add_argument("--threshold", type=float)
    predict.add_argument("--json", action="store_true")

    subparsers.add_parser("info", help="Show saved model metadata and test metrics")
    subparsers.add_parser("serve", help="Start the REST API with uvicorn")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        train_main([
            "--data", args.data, "--model", args.model, "--metrics", args.metrics,
            "--test-size", str(args.test_size), "--folds", str(args.folds),
            "--min-df", str(args.min_df),
        ] + (["--no-download"] if args.no_download else []))
        return 0

    try:
        classifier = get_classifier()
    except (ModelUnavailableError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.command == "predict":
        result = classifier.predict(args.message, args.threshold)
        if args.json:
            print(json.dumps(result, indent=2))
            return 0
        verdict = "SPAM" if result["label"] == "spam" else "HAM"
        print(f"\n  {verdict}  ·  spam score {result['spam_score']:.1%}  ·  {result['risk']} risk")
        print(f"  confidence: {result['confidence']:.1%}  |  model: {result['model_name']}")
        if result["explanation"]:
            print("\n  Top signals:")
            for feature in result["explanation"][:5]:
                arrow = "spam" if feature["direction"] == "spam" else "ham "
                print(f"    [{arrow}] {feature['feature']:<24} {feature['weight']:+.3f}")
        print()
        return 0

    if args.command == "info":
        print(json.dumps(classifier.metadata, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
