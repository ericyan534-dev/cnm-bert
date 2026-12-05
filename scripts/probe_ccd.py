"""Structural probing on the Chinese Character Dataset (CCD) of Wu et al. (2025), Section 4.3.

Each character is encoded alone as ``[CLS] x [SEP]`` by a frozen encoder, and linear probes on
the hidden state of ``x`` predict the four CCD annotations: top-level layout (8-way macro-F1),
radical set (set F1), stroke count (MAE) and stroke-type sequence (F1). Three splits: IID, the
long-tail tier split, and its OOV slice, the long-tail test characters that the model's own
tokenizer maps to ``[UNK]``.

The input is CCD as JSON lines, one character per line:
``{"char": "花", "structure": "top-bottom", "radicals": ["艹", "化"], "strokes": "一丨丨ノ丨ノフ",
"stroke_count": 7, "tier": 1}``; ``structure`` is null where CCD has no layout label.

    python scripts/probe_ccd.py --config configs/probe/ccd.yaml --model outputs/pretrain/base/final
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

import cnm_bert  # noqa: F401  registers CNM-BERT with the Auto classes
from cnm_bert.build import load_config

log = logging.getLogger("probe_ccd")


@torch.no_grad()
def encode(model_path: str, chars: list[str], batch_size: int) -> tuple[Tensor, list[bool]]:
    """Frozen hidden states at the character position, and whether the character is [UNK]."""
    tok, model = AutoTokenizer.from_pretrained(model_path), AutoModel.from_pretrained(model_path)
    model.eval()
    states, unknown = [], []
    for i in range(0, len(chars), batch_size):
        enc = tok(chars[i : i + batch_size], padding=True, return_tensors="pt")
        states.append(model(**enc).last_hidden_state[:, 1])
        unknown += (enc["input_ids"][:, 1] == tok.unk_token_id).tolist()
    return torch.cat(states), unknown


def set_f1(gold: list[set[str]], pred: list[set[str]]) -> float:
    scores = [
        2 * len(g & p) / (len(g) + len(p)) if g or p else 1.0
        for g, p in zip(gold, pred, strict=True)
    ]
    return 100 * sum(scores) / max(1, len(scores))


def sequence_f1(gold: list[str], pred: list[str]) -> float:
    """F1 between stroke-type sequences, counting matched stroke types as a multiset."""
    scores = []
    for g, p in zip(gold, pred, strict=True):
        overlap = sum((Counter(g) & Counter(p)).values())
        scores.append(2 * overlap / (len(g) + len(p)) if g or p else 1.0)
    return 100 * sum(scores) / max(1, len(scores))


class Probes(nn.Module):
    def __init__(
        self, hidden: int, layouts: list[str], radicals: list[str], strokes: str, length: int
    ):
        super().__init__()
        self.layouts, self.radicals, self.strokes, self.length = layouts, radicals, strokes, length
        self.layout = nn.Linear(hidden, len(layouts))
        self.radical = nn.Linear(hidden, len(radicals))
        self.count = nn.Linear(hidden, 1)
        self.sequence = nn.Linear(
            hidden, length * (len(strokes) + 1)
        )  # last class ends the sequence

    def loss(self, x: Tensor, rows: list[dict[str, Any]]) -> Tensor:
        has_layout = [i for i, r in enumerate(rows) if r["structure"] in self.layouts]
        layout = torch.tensor([self.layouts.index(rows[i]["structure"]) for i in has_layout])
        radicals = torch.tensor([[float(c in r["radicals"]) for c in self.radicals] for r in rows])
        counts = torch.tensor([float(r["stroke_count"]) for r in rows])
        end = len(self.strokes)
        sequences = torch.tensor(
            [
                [self.strokes.index(s) for s in r["strokes"][: self.length]]
                + [end] * (self.length - len(r["strokes"][: self.length]))
                for r in rows
            ]
        )
        logits = self.sequence(x).view(len(rows), self.length, -1)
        terms = [
            F.binary_cross_entropy_with_logits(self.radical(x), radicals),
            F.mse_loss(self.count(x).squeeze(1), counts),
            F.cross_entropy(logits.flatten(0, 1), sequences.flatten()),
        ]
        if has_layout:
            terms.append(F.cross_entropy(self.layout(x[has_layout]), layout))
        return torch.stack(terms).sum()

    @torch.no_grad()
    def score(self, x: Tensor, rows: list[dict[str, Any]]) -> dict[str, float]:
        labelled = [i for i, r in enumerate(rows) if r["structure"] in self.layouts]
        layout_pred = self.layout(x).argmax(1).tolist()
        probs = torch.sigmoid(self.radical(x))
        radical_pred = [
            {self.radicals[j] for j in (p > 0.5).nonzero().flatten().tolist()}
            or {self.radicals[int(p.argmax())]}
            for p in probs
        ]
        steps = self.sequence(x).view(len(rows), self.length, -1).argmax(-1).tolist()
        end = len(self.strokes)
        stroke_pred = [
            "".join(self.strokes[s] for s in [*row, end][: [*row, end].index(end)]) for row in steps
        ]
        counts = self.count(x).squeeze(1)
        gold_counts = torch.tensor([float(r["stroke_count"]) for r in rows])
        return {
            "structure_f1": 100
            * float(
                f1_score(
                    [rows[i]["structure"] for i in labelled],
                    [self.layouts[layout_pred[i]] for i in labelled],
                    average="macro",
                )
            )
            if labelled
            else float("nan"),
            "radical_f1": set_f1([set(r["radicals"]) for r in rows], radical_pred),
            "stroke_count_mae": float((counts - gold_counts).abs().mean()),
            "stroke_f1": sequence_f1([r["strokes"] for r in rows], stroke_pred),
            "characters": float(len(rows)),
        }


def probe(
    x: Tensor, rows: list[dict[str, Any]], train: list[int], test: list[int], cfg: dict[str, Any]
) -> dict[str, float]:
    torch.manual_seed(cfg["seed"])
    train_rows = [rows[i] for i in train]
    probes = Probes(
        x.size(1),
        sorted({r["structure"] for r in train_rows if r["structure"]}),
        sorted({c for r in train_rows for c in r["radicals"]}),
        "".join(sorted({s for r in rows for s in r["strokes"]})),
        cfg["max_strokes"],
    )
    optimiser = torch.optim.Adam(probes.parameters(), lr=cfg["learning_rate"])
    for _ in range(cfg["epochs"]):
        for i in range(0, len(train), cfg["batch_size"]):
            batch = train[i : i + cfg["batch_size"]]
            optimiser.zero_grad()
            probes.loss(x[batch], [rows[j] for j in batch]).backward()
            optimiser.step()
    return probes.score(x[test], [rows[i] for i in test])


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    rows = [
        json.loads(line)
        for line in Path(cfg["data"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    x, unknown = encode(args.model, [r["char"] for r in rows], cfg["batch_size"])
    order = list(range(len(rows)))
    random.Random(cfg["seed"]).shuffle(order)
    cut = int(len(order) * (1 - cfg["iid_test_fraction"]))
    tail_train = [i for i, r in enumerate(rows) if r["tier"] in cfg["train_tiers"]]
    tail_test = [i for i, r in enumerate(rows) if r["tier"] in cfg["test_tiers"]]
    splits = {
        "iid": (order[:cut], order[cut:]),
        "long_tail": (tail_train, tail_test),
        "oov": (tail_train, [i for i in tail_test if unknown[i]]),
    }
    results = {
        name: probe(x, rows, train, test, cfg) for name, (train, test) in splits.items() if test
    }
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        "| Split | Characters | Structure F1 | Radical F1 | Stroke count MAE | Stroke F1 |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s} | {int(r['characters'])} | {r['structure_f1']:.1f} | {r['radical_f1']:.1f} | "
        f"{r['stroke_count_mae']:.2f} | {r['stroke_f1']:.1f} |"
        for s, r in results.items()
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n".join(lines))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
