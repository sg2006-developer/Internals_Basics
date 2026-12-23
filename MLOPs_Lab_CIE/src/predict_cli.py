"""Command-line predictor (CIE Task 2; this is the Docker `cli` target's entrypoint).

    python -m src.predict_cli --slope_degrees 31.9 --rainfall_mm 315.3 \
        --soil_depth_m 2.4 --vegetation_index 0.6
"""

from __future__ import annotations

import argparse
import json
import sys

from src import config
from src.predictor import ModelNotFoundError, Predictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict land_stability_score")
    for name, (lo, hi) in config.FEATURE_RANGES.items():
        parser.add_argument(f"--{name}", type=float, required=True, help=f"range {lo}-{hi}")
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="also write results/step2_s3.json (CIE proof file)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    features = {name: getattr(args, name) for name in config.FEATURES}

    for name, (lo, hi) in config.FEATURE_RANGES.items():
        if not lo <= features[name] <= hi:
            parser.error(f"--{name} must be between {lo} and {hi}, got {features[name]}")

    try:
        predictor = Predictor()
    except ModelNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    result = {
        "image_name": "geosurvey-predictor",
        "image_tag": "v1",
        "base_image": "python:3.12-slim",
        "test_input": features,
        "prediction": predictor.predict_one(features),
    }
    if args.save_result or config.RECORD_RESULTS:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (config.RESULTS_DIR / "step2_s3.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
