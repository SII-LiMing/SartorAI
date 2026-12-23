#!/usr/bin/env python3
"""Regenerate rule-based prompts for batch_ids; no arguments required."""

import json
from pathlib import Path

from tqdm import tqdm

from build_prompts import find_yaml_files, parse_design_yaml

batch_ids = range(0, 172)

DATASET_ROOT = Path(
    "/inspire/hdd/global_user/liming-253108120187/SartorAI/GCD-Verse/GCD-Verse"
)


def main() -> None:
    yaml_files = []
    for batch_id in batch_ids:
        root = DATASET_ROOT / f"batch_{batch_id}" / "random_body"
        if not root.is_dir():
            raise FileNotFoundError(f"Batch directory not found: {root}")
        batch_files = find_yaml_files(root, "design_params.yaml")
        if not batch_files:
            raise FileNotFoundError(f"No design parameter YAML files found: {root}")
        yaml_files.extend(batch_files)

    with tqdm(yaml_files, desc="Rebuild prompts", unit="case") as progress:
        for yaml_path in progress:
            prompt = parse_design_yaml(yaml_path)
            output = yaml_path.parent / f"{yaml_path.parent.name}_prompts.json"
            temporary = output.with_suffix(".json.tmp")
            try:
                temporary.write_text(
                    json.dumps(prompt, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)

    print(f"Done: regenerated {len(yaml_files)} rule-based prompt files.")


if __name__ == "__main__":
    main()
