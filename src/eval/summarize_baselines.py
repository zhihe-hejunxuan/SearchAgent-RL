#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.input_dir)
    summaries = {}
    for path in sorted(root.glob("*_summary.json")):
        summaries[path.stem.replace("_summary", "")] = json.loads(path.read_text())

    Path(args.output).write_text(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
