"""Section 5.5: parameters added by the structural pathway, and training throughput against BERT.

python scripts/benchmark.py --bert bert-base-chinese --structure data/structure.tsv
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import BertForMaskedLM

from cnm_bert import CNMBertForMaskedLM
from cnm_bert.build import from_bert

log = logging.getLogger("benchmark")
GROUPS: dict[str, str | tuple[str, ...]] = {
    "component table": "bert.structure.component.",
    "operator table": "bert.structure.operator.",
    "binary MLP": "bert.structure.compose.2.",
    "ternary MLP": "bert.structure.compose.3.",
    "special embeddings": "bert.structure.special",
    "LayerNorms": ("bert.structure.leaf_norm.", "bert.structure.node_norm.", "bert.fusion.norm."),
    "fusion projection": ("bert.fusion.weight", "bert.fusion.bias"),
}


def parameter_counts(model: nn.Module) -> dict[str, int]:
    params = dict(model.named_parameters())
    counts = {
        g: sum(p.numel() for n, p in params.items() if n.startswith(prefix))
        for g, prefix in GROUPS.items()
    }
    counts["structural pathway total"] = sum(counts.values())
    counts["auxiliary head (pre-training only)"] = sum(
        p.numel() for n, p in params.items() if n.startswith("aux_head.")
    )
    return counts


def throughput(
    model: nn.Module, batch: dict[str, Tensor], steps: int, device: torch.device
) -> float:
    """Training samples per second over ``steps`` timed steps after two warm-up steps."""
    model.to(device).train()
    batch = {k: v.to(device) for k, v in batch.items()}
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-5)
    autocast = torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")
    for step in range(steps + 2):
        if step == 2:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        with autocast:
            loss = model(**batch).loss
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    return steps * len(batch["input_ids"]) / (time.perf_counter() - start)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bert", default="bert-base-chinese")
    parser.add_argument("--structure", default="data/structure.tsv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    args = parser.parse_args(argv)
    cnm, tokenizer = from_bert(CNMBertForMaskedLM, args.bert, args.structure)
    struct_of = torch.tensor(tokenizer.vocab_struct_ids())
    han = (struct_of >= 2).nonzero().flatten()
    generator = torch.Generator().manual_seed(0)
    input_ids = han[torch.randint(len(han), (args.batch_size, args.length), generator=generator)]
    labels = torch.where(torch.rand(input_ids.shape, generator=generator) < 0.15, input_ids, -100)
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}
    device = torch.device(args.device)
    bert_rate = throughput(BertForMaskedLM.from_pretrained(args.bert), batch, args.steps, device)
    cnm_rate = throughput(cnm, {**batch, "struct_ids": struct_of[input_ids]}, args.steps, device)
    result = {
        "parameters": parameter_counts(cnm),
        "device": str(device),
        "batch_size": args.batch_size,
        "length": args.length,
        "bert_samples_per_second": bert_rate,
        "cnm_samples_per_second": cnm_rate,
        "slowdown_percent": 100 * (1 - cnm_rate / bert_rate),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("%s", json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
