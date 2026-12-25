"""Command-line inference for checking the exported model bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.model.bundle import load_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("models/ai4i_maintenance_bundle.joblib"),
    )
    parser.add_argument(
        "--record-json",
        required=True,
        help="JSON object with type and five sensor fields.",
    )
    parser.add_argument("--no-explain", action="store_true")
    args = parser.parse_args()

    record = json.loads(args.record_json)
    bundle = load_bundle(args.bundle)
    result = bundle.predict_record(record, explain=not args.no_explain)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
