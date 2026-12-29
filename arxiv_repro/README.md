# Reproducing WeTrain

[中文](README.zh-CN.md) · [Report](paper/main.pdf) · [TeX](paper/main.tex) · [Recorded observations](archive/) · [Checksums](SHA256SUMS)

Run commands from the repository root in a Python 3.12 environment. No Git history is needed. Generated files go under `artifacts/report/<mode>/`. Repeating a local run replaces its generated outputs. The archive stays unchanged.

## 1. Verify published numbers offline

```bash
python -m pip install -e ".[repro]"
python arxiv_repro/reproduce.py verify
```

After installation, this uses NumPy and the standard library. It checks input hashes before extracting data. A failed check exits nonzero. See the output directory for complete logs, `runs.csv`, `items.csv` and `paired.json`.

| Report | Source and calculation | Expected result |
|---|---|---|
| Tables 6 and 8 | [Numeric decisions and grades](archive/observations.json) → [extract](analysis/extract.py) → [check table cells](analysis/tables.py) | 72 SFT runs, 16 completed TRL runs, 32 aggregate rows. Independent DDP split on 3/3 faults, shared decision 0/3. Strict client rejected 23/33 proposals, including 19/19 at high LR |
| Tables 10 A–B and 11 | [44 evaluation files](cloud_runs/) → [paired analysis](analysis/paired.py) | 4B +5.99 pp, item p = 0.000809, exploratory Holm p = 0.002426. Low-LR 35B −0.52 pp. Single 24-step 4B run +0.78 pp |
| Figure 2 and §5 | [Schedulers](archive/schedulers.json) → [seed checks](analysis/checks.py) | DDPM cosine comparison raw p = 0.0390625, Holm p = 0.1171875 |
| §5.2 | [Flag vs gate](archive/gloo.json) and [scaling](archive/barrier_scaling/) | 1,008 decisions, 756 vetoes. The slower rank's median was 105 vs 438 microseconds. Timing varies by host |

The MATH-500 screening pool uses a prefix of the test split. Indices 320–383 were excluded from training but reused for comparisons. The 4B result averages two generations per item across three local seeds. The 384 completions form 64 paired items. The exact two-sided test flips signs of paired differences while preserving their magnitudes. The 95% percentile interval resamples items 20,000 times (NumPy seed 42). Only two seeds improved. The three-seed test gives p = 0.50. Stored grades are reused. The two 16-item Stage 1 files are outside these 44 files.

```bash
python -m pip install reportlab
python arxiv_repro/reproduce.py figures
```

Outputs fig1–fig5 follow print order. Figures 2 and 5 are redrawn from the archive. Figures 1, 3 and 4 use the supplied vector PDFs. The [editable Figure 1](analysis/architecture.html) includes the icons. To reprint it in Chromium, use CSS page size and background graphics without headers or footers. Build the report with `cd arxiv_repro/paper && tectonic main.tex` in a separate shell.

## 2. Run new experiments locally

```bash
python -m pip install torch
python arxiv_repro/reproduce.py cpu
python arxiv_repro/reproduce.py p2
python arxiv_repro/reproduce.py synthetic
python arxiv_repro/reproduce.py schedulers
```

- **cpu** uses PyTorch with Gloo and local TCP sockets. It exercises 19 contracts (including simulated clients), a live stdio MCP subprocess with 100 scripted cases, local ICVL autograd, a two-process flag comparison and the real F1/F3/F4 fault suite. F1a pre-commit accuracy was 79.61% versus 31.95% after weight-only restoration. F3 and F4 verify optimizer state hashes. These tests do not need weights or a remote account.
- **p2** reruns the skip controls, latency and Brier checks. **schedulers** trains DDPM and ViT and runs the threshold sweep using MPS when available, otherwise CPU. It reuses the archived SmolLM2 row unless given `--rerun-smol`. The release check on MPS reproduced the recorded DDPM, ViT and threshold summaries. On CPU, full ViT reached 95.03% versus 95.52% on MPS.
- **synthetic** Run both synthetic ICVL regimes with five seeds each, without model downloads. The historical arm name `active` means the gate can activate. In the paper, α remained zero in all ten runs.
- **critic** runs the optional SmolLM2 collapse probe and synthetic credit studies. Install Transformers and set `MATH500_FILE` to the local HuggingFaceH4/MATH-500 test.jsonl and `SMOLLM2_DIR` to a local HuggingFaceTB/SmolLM2-135M snapshot. The same inputs apply to `schedulers --rerun-smol`. The scripts also recognize a single matching default HF cache snapshot.
- For other proxy workloads use `PYTHONPATH=src python scripts/benchmark_all_19_frameworks_live.py`. The 12 compact proxy tasks do not establish native multi-node performance. For symbolic latency run `PYTHONPATH=src python scripts/benchmark_control_plane_overhead.py --steps 5000`.

Figure 1 covers [19 contract targets](archive/adapter_contracts.json). L4 refers to shared checks. Gloo is separate, and the DPO proxy and two-GPU GRPO experiment both count as TRL. Table 7 reports the original 1.1514 ms synthetic loop mean. The [release CPU repeat](archive/control_plane_5000_cpu.json) averaged 1.5495 ms over 5,000 steps on macOS arm64 with Python 3.12.16. Both include JSONL logging and exclude collectives, KL preview and checkpointing.

## 3. Preview larger runs

```bash
python arxiv_repro/queues.py trl
python arxiv_repro/queues.py sft
python arxiv_repro/queues.py clamp
python arxiv_repro/queues.py 4b
```

Only append `--execute` to start a queue. Choose a fresh `--output /path/to/run` for each repetition. Use the same root across the three GPU queues. Logs and checkpoints stay local. The launcher refuses to reuse a started queue and keeps failed logs. Budget disk for all checkpoints. The three legacy shell entry points also default to previews.

**TRL and SFT.** Use a separate Linux environment with two BF16 GPUs. The recorded environment had two A800 80 GB GPUs, PyTorch 2.12.0+cu130, TRL 1.9.0, Transformers 5.24.1 and Accelerate 1.16.0. Install compatible CUDA PyTorch first, then `python -m pip install -e ".[repro]" datasets trl==1.9.0 transformers==5.24.1 accelerate==1.16.0`. Provide openai/gsm8k (main) via the HF cache or network. SFT_MODEL and AGENT_MODEL default to Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-7B-Instruct. Use absolute local directories to override. Reserve localhost port 8001 for the SFT controller. Run the queues sequentially.

TRL runs one base evaluation and 17 attempts. If the ungated NaN run fails, the launcher continues the remaining jobs, retains stderr and exits nonzero. Inspect the log before attributing the failure. SFT runs 60 original cases plus 12 clamp cases. After all three suites, use `python arxiv_repro/analysis/extract.py artifacts/report/training` to write a new runs.csv in the current directory for the 88 comparable runs. The extractor excludes the extra ungated NaN control even if it succeeds. To regenerate the numeric archive use `python arxiv_repro/analysis/export_runs.py artifacts/report/training > observations.json`. Inspect new data before publication.

**PyTRIO.** The 4b queue requires PyTorch, Transformers, a compatible PyTRIO SDK, authorized service access, model availability and paid compute. Authenticate with your own SDK configuration. The launcher disables SwanLab and trains a fresh critic. It uses the shared screening cache under `artifacts/icvl_cache`. It writes a new paired analysis after the three seeds finish. Hosted sampling has no explicit seed in this runner. Historical private critic URIs and SDK workarounds are excluded. Hardware, tokenizers and service revisions can change results. Never commit credentials, local logs or weights.

## Provenance and limits

| Snapshot | Integrated content |
|---|---|
| 73bab07 | Proxy benchmarks, ICVL helpers, control CLI and demo |
| 5320394 | Audit programs, numeric records and the extended RLVR runner |
| f21a287 | Package layout, TRL callbacks and outer-loop drivers |

The consolidated tree retains the non-finite adapter fixes. The original TRL study supplied norms directly to the barrier. Single-node GPU results do not cover every adapter. Historical failure stderr, full remote traces, raw model generations, proprietary checkpoints and some exploratory runs are unavailable. Tables 9 and 10C remain reported results with run identifiers. The old generic McNemar utility is not used for the report's paired sign flips.
