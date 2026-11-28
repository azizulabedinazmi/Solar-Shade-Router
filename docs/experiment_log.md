# Experiment log

One entry per run or decision: date, what ran, config, commit, outcome, surprises.

## 2026-11-29: Phase 3 scaffold checks (local CPU, no real data)
- `pytest`: 24 passed. Covers shadow length vs H/tan(elevation), sun position sanity for Dhaka, heat index (hand-computed case), router behaviour, run logging, SegFormer widening, a 2-process DDP run (gloo on CPU), and wall-clock stop plus resume.
- 2-process DDP on CPU: `samples_per_rank` = [16, 16] in both epochs, so the work was split across both processes.
- Bugs found and fixed while testing:
  1. `--max-wall-hours 0` was ignored (0 treated as unset).
  2. A run stopped mid-epoch resumed at the next epoch and skipped the rest of the interrupted one. It now redoes that epoch.
  3. PLAN.md edge-cost formula had a sign error that made sunny edges cheaper when w < 1/a. Corrected to length x (1 + (a - 1) w s).
- transformers 5.x renamed SegFormer's module path (`stages.0...` instead of `encoder.patch_embeddings.0...`). The input-conv finder searches by shape so it works on both.
- Not yet checked: NCCL on real GPUs. That needs `scripts/check_gpus.py` on Kaggle (see kaggle/KAGGLE.md).
