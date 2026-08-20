"""Command line interface for the trustworthy ML project."""

from __future__ import annotations

import argparse
import json

from trustworthy_ml.config import ensure_directories, load_config
from trustworthy_ml.pipeline import prepare_data, run_all, run_classical, run_deep_learning, run_explainability


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Uncertainty-aware explainable ML for the UCI Adult dataset")
    parser.add_argument("command", choices=["download", "classical", "deep", "explain", "run"])
    parser.add_argument("--config", default="configs/default.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    ensure_directories(config)
    if args.command == "run":
        print(json.dumps(run_all(args.config), indent=2))
        return
    split = prepare_data(config)
    if args.command == "download":
        print(f"Dataset ready at {config['data']['local_path']}")
    elif args.command == "classical":
        print(json.dumps(run_classical(config, split), indent=2))
    elif args.command == "deep":
        print(json.dumps(run_deep_learning(config, split), indent=2))
    elif args.command == "explain":
        run_explainability(config, split)
        print(f"XAI reports written to {config['project']['output_dir']}")


if __name__ == "__main__":
    main()
