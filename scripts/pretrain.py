"""Pre-train CNM-BERT (Section 3.5) with every hyper-parameter read from one config.

python scripts/pretrain.py --config configs/pretrain/base.yaml
torchrun --nproc_per_node 8 scripts/pretrain.py --config configs/pretrain/base.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch.distributed as dist
from datasets import load_dataset
from transformers import Trainer, TrainingArguments

from cnm_bert import CNMBertForMaskedLM
from cnm_bert.build import from_bert, load_config
from cnm_bert.data import WholeWordMaskCollator, encode_with_words
from cnm_bert.optim import Lamb

log = logging.getLogger("pretrain")


def training_arguments(training: dict[str, Any]) -> TrainingArguments:
    """Gradient accumulation is derived so that the effective batch is exactly as configured."""
    training = dict(training)
    effective = training.pop("effective_batch_size")
    world = dist.get_world_size() if dist.is_initialized() else 1
    per_step = training["per_device_train_batch_size"] * world
    if effective % per_step:
        raise ValueError(f"effective batch {effective} is not a multiple of {per_step}")
    return TrainingArguments(
        gradient_accumulation_steps=effective // per_step,
        remove_unused_columns=False,
        report_to="none",
        **training,
    )


def main(argv: list[str] | None = None) -> dict[str, float]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args(argv).config)
    model_cfg, data_cfg = config["model"], config["data"]
    model, tokenizer = from_bert(
        CNMBertForMaskedLM, model_cfg["init_from"], model_cfg["structure"], **model_cfg["config"]
    )
    files = {"train": data_cfg["train_file"], "validation": data_cfg["validation_file"]}
    raw = load_dataset("text", data_files=files)
    dataset = raw.map(
        lambda batch: encode_with_words(batch["text"], tokenizer, data_cfg["max_length"]),
        batched=True,
        remove_columns=["text"],
        num_proc=data_cfg.get("num_proc"),
    )
    args = training_arguments(config["training"])
    lamb = (Lamb, {"lr": args.learning_rate, "weight_decay": args.weight_decay})
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=WholeWordMaskCollator(
            tokenizer, data_cfg["mlm_probability"], data_cfg["whole_word_mask"], seed=args.seed
        ),
        optimizer_cls_and_kwargs=lamb if config["optimizer"] == "lamb" else None,
    )
    trainer.train()
    metrics = trainer.evaluate()
    final = Path(config["training"]["output_dir"]) / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    log.info("%s", metrics)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
