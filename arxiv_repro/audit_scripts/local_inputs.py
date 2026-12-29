"""Local files for the optional SmolLM2 audits."""

import os
from pathlib import Path


def snapshots():
    hub = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"

    def resolve(key, pattern):
        if os.getenv(key):
            path = Path(os.environ[key]).expanduser()
            if path.exists():
                return path
        else:
            matches = sorted(hub.glob(pattern))
            if len(matches) == 1:
                return matches[0]
        raise FileNotFoundError(f"Set {key} to an existing local path for {pattern}")

    return resolve("MATH500_FILE", "datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"), resolve(
        "SMOLLM2_DIR", "models--HuggingFaceTB--SmolLM2-135M/snapshots/*"
    )
