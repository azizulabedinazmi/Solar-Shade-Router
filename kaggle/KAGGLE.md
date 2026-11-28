# Running on Kaggle with both T4 GPUs

Limits to plan around: about 20 GPU hours left on the account, and **one session runs at most 11 hours**. Every training run stops itself at `max_wall_hours` (8 h in the main config) and can be resumed in the next session.

## 1. Notebook settings (once per notebook)
- **Accelerator:** `GPU T4 x2`. With `GPU P100` or `GPU T4 x1` the training script refuses to start, so you can't burn hours on one GPU by mistake.
- **Internet:** On. Needed to install the package and download the pretrained `nvidia/mit-b2` weights.
- **Persistence:** keep `/kaggle/working` output. It is saved when you click *Save Version*.

## 2. Get the code into the notebook
While the GitHub repo is private, upload the `solar-shade-router` folder as a private Kaggle Dataset named `ssr-code`, without `.venv`, `.env`, `data` or `checkpoints`. Then, in the first cell:

```bash
!cp -r /kaggle/input/ssr-code/solar-shade-router /kaggle/working/
%cd /kaggle/working/solar-shade-router
!pip install -q -e .
```

Kaggle already ships PyTorch and transformers. `pip install -e .` installs only the light extras (pvlib and so on) and does not replace Kaggle's CUDA build of PyTorch.

**Never put the Google key in a notebook cell.** If a notebook needs it, use *Add-ons > Secrets* and read it with `kaggle_secrets.UserSecretsClient`. Training does not need it.

## 3. Check both GPUs (about 2 minutes of quota)
```bash
!nvidia-smi
!torchrun --standalone --nproc_per_node=2 scripts/check_gpus.py
```
Expected last line: `OK: both GPUs (Tesla T4) computed and communicated over NCCL.` Each GPU's speed is printed too.

## 4. Pipeline test on both GPUs (about 2 minutes)
```bash
!torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/smoke_train.yaml
```
Each epoch prints `samples per GPU [16.0, 16.0]`: two numbers, one per GPU, both above zero. The same list is saved in `results/smoke_train/<run>/events.jsonl` as `samples_per_rank`. That line is the proof that both GPUs trained.

## 5. Real training (Phase 4, ask first)
```bash
!torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/segformer_b2.yaml
```
If the session ends before training finishes, the log prints `Resume with --resume <RUN_ID>`. Then:
1. *Save Version* so `/kaggle/working/results` and `/kaggle/working/checkpoints` are kept.
2. In a new session, add that notebook's output as an input. Copy both folders back into `/kaggle/working/`.
3. Run the same command with `--resume <RUN_ID>`. An epoch that was cut off is redone from its start.
