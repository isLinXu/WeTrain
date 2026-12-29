"""Compatibility entry point. Keep the paper and example on the same runner."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arxiv_repro.cloud_runs.train_icvl_ablation import (
    compute_rollout_length_stats,
    main,
    select_golden_zone_problems,
)

__all__ = ["compute_rollout_length_stats", "main", "select_golden_zone_problems"]

if __name__ == "__main__":
    raise SystemExit(main())
