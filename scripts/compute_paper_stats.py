#!/usr/bin/env python3
"""Zero-dependency statistical significance toolkit for WeTrain arXiv Technical Report.

Computes exact paired statistical tests from per-problem evaluation JSONL files:
- Paired Bootstrap 95% Confidence Interval (10,000 resamples)
- Exact two-sided McNemar's test p-value for paired binary pass/fail outcomes
- Paired Permutation test p-value for continuous metrics (pass_rate, mean_tokens, truncation_rate)
- Ready-to-paste LaTeX table rows

Usage::

    python scripts/compute_paper_stats.py \
      --baseline artifacts/eval/grpo_eval.jsonl \
      --candidate artifacts/eval/wetrain_icvl_hybrid_eval.jsonl \
      --baseline-name GRPO --candidate-name WeTrain
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def load_eval_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        records[str(row["problem_id"])] = row
    return records


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean_diff, ci_low, ci_high)`` via paired bootstrap resampling."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
    return mean_diff, boot_means[lo_idx], boot_means[hi_idx]


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar's test p-value via binomial tail sum.

    - ``b``: problems where baseline=1 and candidate=0
    - ``c``: problems where baseline=0 and candidate=1
    """
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_permutation_pvalue(
    diffs: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(sum(diffs) / n)
    if obs <= 1e-12:
        return 1.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        signed_sum = 0.0
        for d in diffs:
            signed_sum += d if rng.getrandbits(1) else -d
        if abs(signed_sum / n) >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_resamples + 1)


def compare_eval_runs(
    baseline_records: dict[str, dict[str, Any]],
    candidate_records: dict[str, dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    common_ids = sorted(set(baseline_records) & set(candidate_records))
    if not common_ids:
        raise ValueError("No overlapping problem_id entries between baseline and candidate")

    base_pass = [float(baseline_records[pid]["pass_rate"]) for pid in common_ids]
    cand_pass = [float(candidate_records[pid]["pass_rate"]) for pid in common_ids]
    pass_diffs = [c - b for b, c in zip(base_pass, cand_pass, strict=True)]

    base_toks = [float(baseline_records[pid].get("mean_tokens", 0.0)) for pid in common_ids]
    cand_toks = [float(candidate_records[pid].get("mean_tokens", 0.0)) for pid in common_ids]
    tok_diffs = [c - b for b, c in zip(base_toks, cand_toks, strict=True)]

    base_trunc = [float(baseline_records[pid].get("truncation_rate", 0.0)) for pid in common_ids]
    cand_trunc = [float(candidate_records[pid].get("truncation_rate", 0.0)) for pid in common_ids]
    trunc_diffs = [c - b for b, c in zip(base_trunc, cand_trunc, strict=True)]

    # Discordant binary counts (pass_rate >= 0.5) for McNemar's test
    b_only = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if b >= 0.5 and c < 0.5)
    c_only = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if b < 0.5 and c >= 0.5)

    p_mean, p_lo, p_hi = paired_bootstrap_ci(pass_diffs, n_resamples=n_resamples, seed=seed)
    t_mean, t_lo, t_hi = paired_bootstrap_ci(tok_diffs, n_resamples=n_resamples, seed=seed + 1)
    tr_mean, tr_lo, tr_hi = paired_bootstrap_ci(trunc_diffs, n_resamples=n_resamples, seed=seed + 2)

    return {
        "n_paired_problems": len(common_ids),
        "pass_rate": {
            "baseline_mean": round(sum(base_pass) / len(common_ids), 4),
            "candidate_mean": round(sum(cand_pass) / len(common_ids), 4),
            "diff_pct_pts": round(p_mean * 100.0, 2),
            "ci95_pct_pts": [round(p_lo * 100.0, 2), round(p_hi * 100.0, 2)],
            "mcnemar_b_only": b_only,
            "mcnemar_c_only": c_only,
            "mcnemar_exact_p": round(exact_mcnemar_pvalue(b_only, c_only), 6),
            "permutation_p": round(paired_permutation_pvalue(pass_diffs, n_resamples=n_resamples, seed=seed), 6),
        },
        "mean_tokens": {
            "baseline_mean": round(sum(base_toks) / len(common_ids), 2),
            "candidate_mean": round(sum(cand_toks) / len(common_ids), 2),
            "diff": round(t_mean, 2),
            "ci95": [round(t_lo, 2), round(t_hi, 2)],
            "permutation_p": round(paired_permutation_pvalue(tok_diffs, n_resamples=n_resamples, seed=seed + 1), 6),
        },
        "truncation_rate": {
            "baseline_mean": round(sum(base_trunc) / len(common_ids), 4),
            "candidate_mean": round(sum(cand_trunc) / len(common_ids), 4),
            "diff_pct_pts": round(tr_mean * 100.0, 2),
            "ci95_pct_pts": [round(tr_lo * 100.0, 2), round(tr_hi * 100.0, 2)],
            "permutation_p": round(paired_permutation_pvalue(trunc_diffs, n_resamples=n_resamples, seed=seed + 2), 6),
        },
    }


def format_latex_row(baseline_name: str, candidate_name: str, stats: dict[str, Any]) -> str:
    pr = stats["pass_rate"]
    tk = stats["mean_tokens"]
    tr = stats["truncation_rate"]
    return (
        f"{candidate_name} vs. {baseline_name} & "
        f"{pr['candidate_mean'] * 100:.2f}\\% ({pr['diff_pct_pts']:+.2f} pp, "
        f"95\\% CI [{pr['ci95_pct_pts'][0]:+.2f}, {pr['ci95_pct_pts'][1]:+.2f}], "
        f"$p={pr['mcnemar_exact_p']:.4f}$) & "
        f"{tk['candidate_mean']:.1f} ({tk['diff']:+.1f}) & "
        f"{tr['candidate_mean'] * 100:.2f}\\% ({tr['diff_pct_pts']:+.2f} pp) \\\\"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute paired bootstrap CI and exact McNemar p-values for arXiv tables.")
    parser.add_argument("--baseline", required=True, help="Baseline per-problem eval JSONL.")
    parser.add_argument("--candidate", required=True, help="Candidate per-problem eval JSONL.")
    parser.add_argument("--baseline-name", default="Baseline")
    parser.add_argument("--candidate-name", default="WeTrain")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    base = load_eval_jsonl(Path(args.baseline))
    cand = load_eval_jsonl(Path(args.candidate))
    stats = compare_eval_runs(base, cand, n_resamples=args.resamples, seed=args.seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\nLaTeX Row:")
    print(format_latex_row(args.baseline_name, args.candidate_name, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
