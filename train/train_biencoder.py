"""
Fine-tune GLiNER2 on annotated content moderation data.

Usage:
    python -m training.train_guard \
        --train data/train.jsonl \
        --eval data/eval.jsonl \
        --output training/gliguard \
        --epochs 5 \
        --batch-size 8 \
        --push-to-hub bogdanminko/gliguard
"""

from __future__ import annotations

import argparse
import logging
import os

from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi
from gliner2.model import Extractor, ExtractorConfig
from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig
import torch


class HubGLiNER2Trainer(GLiNER2Trainer):
    """GLiNER2Trainer that pushes every checkpoint to HF Hub."""

    def __init__(self, model, config, *, hub_repo_id: str, hub_private: bool = True):
        super().__init__(model, config)
        self.hub_repo_id = hub_repo_id
        self._hub_api = HfApi()
        self._hub_api.create_repo(hub_repo_id, private=hub_private, exist_ok=True)
        log.info("Hub push enabled: every checkpoint → %s", hub_repo_id)

    def _save_checkpoint(self, name: str):
        super()._save_checkpoint(name)
        ckpt_dir = Path(self.config.output_dir) / name
        if ckpt_dir.is_dir():
            log.info("Pushing checkpoint '%s' to Hub...", name)
            self._hub_api.upload_folder(
                folder_path=str(ckpt_dir),
                repo_id=self.hub_repo_id,
                path_in_repo=name,
                commit_message=f"checkpoint: {name}",
            )
            log.info("Pushed '%s' to https://huggingface.co/%s", name, self.hub_repo_id)
load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

BASE_MODEL = "bogdanminko/mmBERT-small"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def main() -> None:
    parser = argparse.ArgumentParser(description="Train GLiNER2 content moderation model")
    parser.add_argument("--train", type=str, default="train.jsonl", help="Train JSONL path")
    parser.add_argument("--eval", type=str, default="eval.jsonl", help="Eval JSONL path")
    parser.add_argument("--output", type=str, default="training/gliguard", help="Output directory")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL, help="Base model id")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Eval batch size")
    parser.add_argument("--encoder-lr", type=float, default=1e-5, help="Encoder learning rate")
    parser.add_argument("--task-lr", type=float, default=2e-5, help="Task head learning rate")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--eval-steps", type=int, default=1500, help="Eval every N steps")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (L2 reg)")
    parser.add_argument("--lora", action="store_true", help="Use LoRA")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-dropout", type=float, default=0.4, help="LoRA dropout")
    parser.add_argument("--push-to-hub", type=str, default="raft-security-lab/gliner-guard-biencoder", help="HF repo id to push (e.g. bogdanminko/gliguard)")
    parser.add_argument("--public", action="store_true", help="Push as public repo (default: private)")
    parser.add_argument("--hub-final-only", action="store_true", help="Push only the final model, skip checkpoints")
    parser.add_argument("--debug", action="store_true", help="Debug: 100 train, 50 eval, 1 epoch, eval every 10 steps")
    args = parser.parse_args()

    if args.debug:
        args.epochs = 1
        args.batch_size = 4
        args.grad_accum = 1
        args.eval_steps = 12
        args.output = "training/gliguard_debug"
        log.info("DEBUG mode: 1 epoch, batch=4, eval every 5 steps, 50/10 samples")

    # ── device ─────────────────────────────────────────────────────────────

    # ── model ─────────────────────────────────────────────────────────────
    log.info("Loading base model: %s", args.base_model)
    config = ExtractorConfig(
        model_name="bogdanminko/mmBERT-small",  # вместо deberta-v3
        max_width=12,
        counting_layer="count_lstm_v2",
        token_pooling="first",
        encoder_mode="bi",
        # cross_fuser_heads=6,
        schema_projection_dim=256,
        cache_labels=False,
    )

    model = Extractor(config)

    # ── config ────────────────────────────────────────────────────────────
    config = TrainingConfig(
        output_dir=args.output,
        experiment_name="gliner-guard",
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        encoder_lr=args.encoder_lr,
        task_lr=args.task_lr,
        scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=10.0,
        fp16=False,
        bf16=True,
        weight_decay=args.weight_decay,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=3,
        save_best=True,
        metric_for_best="eval_loss",
        early_stopping=not args.debug,
        early_stopping_patience=3,
        max_train_samples=50 if args.debug else -1,
        max_eval_samples=10 if args.debug else -1,
        use_lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2.0,
        lora_dropout=args.lora_dropout,
        seed=42,
        max_len=384,
    )

    log.info("Config: epochs=%d, batch=%d, grad_accum=%d, effective_batch=%d",
             config.num_epochs, config.batch_size,
             config.gradient_accumulation_steps,
             config.batch_size * config.gradient_accumulation_steps)
    if config.use_lora:
        log.info("LoRA: r=%d, alpha=%.0f", config.lora_r, config.lora_alpha)

    # ── train ─────────────────────────────────────────────────────────────
    if args.push_to_hub and not args.hub_final_only:
        trainer = HubGLiNER2Trainer(
            model, config,
            hub_repo_id=args.push_to_hub,
            hub_private=not args.public,
        )
    else:
        trainer = GLiNER2Trainer(model, config)
    log.info("Starting training: train=%s, eval=%s", args.train, args.eval)
    trainer.train(train_data=args.train, eval_data=args.eval)

    # ── save final ────────────────────────────────────────────────────────
    final_dir = f"{args.output}/final"
    if args.lora:
        from gliner2.training.lora import merge_lora_weights
        log.info("Merging LoRA weights into base model...")
        merge_lora_weights(model)
    log.info("Saving final model to %s", final_dir)
    model.save_pretrained(final_dir)

    if args.push_to_hub and args.hub_final_only:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push_to_hub, private=not args.public, exist_ok=True)
        log.info("Pushing final model to Hub: %s", args.push_to_hub)
        api.upload_folder(
            folder_path=final_dir,
            repo_id=args.push_to_hub,
            commit_message="final model",
        )
        log.info("Pushed to https://huggingface.co/%s", args.push_to_hub)

    log.info("Done.")


if __name__ == "__main__":
    main()
