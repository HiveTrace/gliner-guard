# Training

Scripts to reproduce the GLiNER-Guard model family. All variants share the same multi-task objective;
they differ in backbone and encoder *mode* (uni- vs. bi-encoder). See the root
[README](../README.md) for the model overview and the [data description](../README.md#training-data).

## Variants

| Script | Backbone | Encoder mode | Params | Default Hub target |
|--------|----------|--------------|--------|--------------------|
| [train_uniencoder.py](train_uniencoder.py) | `mmBERT-small` | uni | 147M | `raft-security-lab/gliner-guard-uniencoder` |
| [train_biencoder.py](train_biencoder.py)   | `mmBERT-small` (shared weights) | bi (separate text/label towers, label caching) | 145M | `raft-security-lab/gliner-guard-biencoder` |
| [train_mdeberta.py](train_mdeberta.py)     | `microsoft/mdeberta-v3-base` (via `--base-model`) | uni | 307M (Omni) | `raft-security-lab/gliner-guard-classic` |

The bi-encoder uses `schema_projection_dim=256` and encodes schema labels separately from the input
text, so label embeddings can be cached and reused across requests. **Omni** is the flagship 307M model,
initialized from GLiNER2 Multi (mDeBERTa backbone) for stronger transfer; the paper trains it with
[FlashDeBERTa](https://github.com/Knowledgator/FlashDeBERTa) for memory efficiency.

## Data format

Training expects two JSONL files (`--train`, `--eval`) in the GLiNER2 multi-task format: each line is a
text with span annotations and per-task classification labels. See the
[GLiNER2 training docs](https://github.com/fastino-ai/GLiNER2) for the exact schema. The training
corpus (467,273 samples, 95/5 split) is proprietary; the root README lists the public sources it is
built from.

## Run a single variant

```bash
# from the repo root, with `uv sync` already done
uv run python train/train_uniencoder.py \
    --train train.jsonl \
    --eval  eval.jsonl \
    --output models/gliguard-uni \
    --push-to-hub raft-security-lab/gliner-guard-uniencoder
```

Swap in `train_biencoder.py` for the bi-encoder, or `train_mdeberta.py --base-model microsoft/mdeberta-v3-base`
for the mDeBERTa (Omni-style) backbone. Add `--public` to push a public repo (default is private), and
`--debug` for a fast smoke run (1 epoch, tiny sample, frequent eval):

```bash
uv run python train/train_uniencoder.py --debug --train train.jsonl --eval eval.jsonl
```

## Train all variants

[run_all.sh](run_all.sh) trains each backbone sequentially and isolates failures (an OOM/crash in one
variant does not stop the rest); logs go to `log_<slot>.txt`.

```bash
cd train && bash run_all.sh
```

## Hyperparameters (paper, Table 7)

Defaults live in each script's `TrainingConfig` and are overridable via CLI flags.

| Setting | uni / bi-encoder | Omni | Flag |
|---------|------------------|------|------|
| Backbone | mmBERT-small | mDeBERTa (GLiNER2-Multi-v1) | `--base-model` |
| Max sequence length | 384 | 384 | — |
| Max span width | 12 | 8 | — |
| Epochs | 3 | 3 | `--epochs` |
| Batch size | 64 | 32 | `--batch-size` |
| Encoder LR | 1e-5 | 1e-5 | `--encoder-lr` |
| Task-head LR | 2e-5 | 2e-5 | `--task-lr` |
| Scheduler | cosine, 0.1 warmup | cosine, 0.1 warmup | — |
| Optimizer | AdamW | AdamW | — |
| Weight decay | 0.01 | 0.01 | `--weight-decay` |
| Max gradient norm | 10.0 | 10.0 | — |
| Precision | bf16 | bf16 | — |
| Seed | 42 | 42 | — |
| LoRA (optional) | off; r=16, α=2r, dropout 0.4 | — | `--lora`, `--lora-r`, `--lora-dropout` |

Checkpoints (`save_total_limit=3`, best kept by `eval_loss`, early stopping patience 3) are pushed to
the Hub as training progresses; `--hub-final-only` (bi-encoder script) uploads only the final merged
model.

## Compute

All variants were trained on a single **NVIDIA A100 80 GB**. The uni- and bi-encoders take ~8 GPU-hours
each; Omni takes ~30 GPU-hours (larger mDeBERTa backbone + FlashDeBERTa). Total for the released family:
**~46 GPU-hours**.

## Requirements

- A CUDA GPU (bf16 enabled; scripts set TF32 matmul).
- A Hugging Face token with write access if using `--push-to-hub`. Scripts call `load_dotenv()`, so a
  repo-root `.env` with `HF_TOKEN=...` is picked up automatically.