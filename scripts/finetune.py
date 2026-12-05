"""Fine-tune on CLUE, MRC and NER with the protocol of Section 4.4 and Table 6.

Every task runs over the learning-rate grid and the seeds, keeps the best epoch on dev (early
stopping), picks the learning rate with the best mean dev score, and writes test predictions
from that learning rate's best seed. Any Hugging Face encoder runs through the same code, so
released baselines and CNM-BERT checkpoints share one protocol.

    python scripts/finetune.py --config configs/finetune/clue.yaml \
        --model outputs/pretrain/base/final
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from numpy.typing import NDArray
from transformers import (
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForMultipleChoice,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

import cnm_bert  # noqa: F401  registers CNM-BERT with the Auto classes
from cnm_bert.build import load_config

log = logging.getLogger("finetune")
CLUE = {"afqmc", "tnews", "iflytek", "cmnli", "csl", "cluewsc2020"}
AUTO = {
    "cls": AutoModelForSequenceClassification,
    "qa": AutoModelForQuestionAnswering,
    "mc": AutoModelForMultipleChoice,
    "ner": AutoModelForTokenClassification,
}
Metric = Callable[[Any], dict[str, float]]


def kind(task: str) -> str:
    if task in CLUE:
        return "cls"
    return {"cmrc2018": "qa", "drcd": "qa", "c3": "mc"}.get(task, "ner")


# ---------------------------------------------------------------- data: one table per task kind
def clue_text(task: str, row: dict[str, Any]) -> tuple[str, str | None]:
    if task == "csl":
        return "；".join(row["keyword"]), row["abst"]
    if task == "cluewsc2020":  # mark the noun with _ _ and the pronoun with [ ]
        text, t = row["text"], row["target"]
        marks = sorted(
            [(t["span1_index"], t["span1_text"], "_"), (t["span2_index"], t["span2_text"], "[]")],
            reverse=True,
        )
        for index, span, mark in marks:
            text = text[:index] + mark[0] + span + mark[-1] + text[index + len(span) :]
        return text, None
    if "sentence1" in row:
        return row["sentence1"], row["sentence2"]
    return row["sentence"], None


def read_bio(path: Path) -> Dataset:
    """Character-per-line NER files (``char tag``), sentences separated by blank lines."""
    sentences: list[dict[str, Any]] = []
    chars: list[str] = []
    tags: list[str] = []
    for line in [*path.read_text(encoding="utf-8").splitlines(), ""]:
        if line.strip():
            char, tag = line.split()[:2]
            chars.append(char)
            tags.append(tag)
        elif chars:
            sentences.append({"id": len(sentences), "text": "".join(chars), "tags": tags})
            chars, tags = [], []
    return Dataset.from_list(sentences)


def load_task(task: str, config: dict[str, Any]) -> tuple[DatasetDict, list[str]]:
    """The task's splits and, for classification and NER, its label names."""
    if kind(task) == "ner":
        root = Path(config["ner_data"][task])
        data = DatasetDict(
            {s: read_bio(root / f"{s}.txt") for s in ("train", "validation", "test")}
        )
        names = sorted({t for row in data["train"]["tags"] for t in row})
        return data, names
    data = load_dataset("clue/clue", task)
    names = data["train"].features["label"].names if kind(task) == "cls" else []
    return data, names


# ---------------------------------------------------------------- features
def featurise(
    task: str,
    data: DatasetDict,
    tok: PreTrainedTokenizerBase,
    names: list[str],
    cfg: dict[str, Any],
) -> DatasetDict:
    limit, length, k = cfg.get("max_samples"), cfg["max_length"], kind(task)
    data = DatasetDict(
        {s: d.select(range(min(limit, len(d)))) if limit else d for s, d in data.items()}
    )

    def cls(batch: dict[str, list[Any]]) -> dict[str, Any]:
        rows = [
            dict(zip(batch, values, strict=True)) for values in zip(*batch.values(), strict=True)
        ]
        texts = [clue_text(task, r) for r in rows]
        pairs = [p for _, p in texts]
        enc = tok(
            [t for t, _ in texts],
            pairs if pairs[0] is not None else None,
            truncation=True,
            max_length=length,
        )
        return {**enc, "labels": [label if label >= 0 else -100 for label in batch["label"]]}

    def ner(batch: dict[str, list[Any]]) -> dict[str, Any]:
        enc = tok(batch["text"], truncation=True, max_length=length, return_offsets_mapping=True)
        index = {n: i for i, n in enumerate(names)}
        enc["labels"] = [
            [index.get(tags[s], -100) if e > s else -100 for s, e in offsets]
            for tags, offsets in zip(batch["tags"], enc.pop("offset_mapping"), strict=True)
        ]
        return dict(enc)

    def mc(batch: dict[str, list[Any]]) -> dict[str, Any]:
        firsts, seconds, labels = [], [], []
        for context, question, choices, answer in zip(
            batch["context"], batch["question"], batch["choice"], batch["answer"], strict=True
        ):
            padded = (choices + [""] * 4)[:4]
            firsts += ["".join(context)] * 4
            seconds += [question + choice for choice in padded]
            labels.append(choices.index(answer) if answer in choices else -100)
        enc = tok(firsts, seconds, truncation="only_first", max_length=length)
        return {key: [v[i : i + 4] for i in range(0, len(v), 4)] for key, v in enc.items()} | {
            "labels": labels
        }

    def qa(batch: dict[str, list[Any]]) -> dict[str, Any]:
        enc = tok(
            batch["question"],
            batch["context"],
            truncation="only_second",
            max_length=length,
            stride=cfg["doc_stride"],
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        starts, ends, example_ids = [], [], []
        for i, offsets in enumerate(enc["offset_mapping"]):
            sample, sequence = enc["overflow_to_sample_mapping"][i], enc.sequence_ids(i)
            answers = batch["answers"][sample]
            example_ids.append(batch["id"][sample])
            enc["offset_mapping"][i] = [
                o if s == 1 else None for o, s in zip(offsets, sequence, strict=True)
            ]
            start_pos = end_pos = 0
            if answers["text"]:
                a_start = answers["answer_start"][0]
                a_end = a_start + len(answers["text"][0])
                inside = [
                    j
                    for j, o in enumerate(enc["offset_mapping"][i])
                    if o and o[0] < a_end and o[1] > a_start
                ]
                if inside and enc["offset_mapping"][i][inside[0]][0] <= a_start:
                    start_pos, end_pos = inside[0], inside[-1]
            starts.append(start_pos)
            ends.append(end_pos)
        enc.pop("overflow_to_sample_mapping")
        return {**enc, "start_positions": starts, "end_positions": ends, "example_id": example_ids}

    fn = {"cls": cls, "ner": ner, "mc": mc, "qa": qa}[k]
    return DatasetDict(
        {s: d.map(fn, batched=True, remove_columns=d.column_names) for s, d in data.items()}
    )


# ---------------------------------------------------------------- metrics
def normalise(text: str) -> str:
    return "".join(c for c in text.lower() if unicodedata.category(c)[0] not in "PZ")


def mrc_scores(prediction: str, golds: list[str]) -> tuple[float, float]:
    """CMRC 2018 scoring: exact match, and F1 over the longest common substring."""
    best_em = best_f1 = 0.0
    p = normalise(prediction)
    for gold in golds:
        g = normalise(gold)
        table = [[0] * (len(g) + 1) for _ in range(len(p) + 1)]
        lcs = 0
        for i in range(len(p)):
            for j in range(len(g)):
                if p[i] == g[j]:
                    table[i + 1][j + 1] = table[i][j] + 1
                    lcs = max(lcs, table[i + 1][j + 1])
        f1 = 0.0 if lcs == 0 else 2 * lcs / (len(p) + len(g))
        best_em, best_f1 = max(best_em, float(p == g)), max(best_f1, f1)
    return best_em, best_f1


def spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Entity spans from BIO or BMES/BIOES tags."""
    found, start, label = set(), None, ""
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, kind_ = tag.partition("-")
        if start is not None and (prefix in ("O", "B", "S") or kind_ != label):
            found.add((start, i, label))
            start = None
        if prefix in ("B", "S") or (prefix in ("I", "M", "E") and start is None):
            start, label = i, kind_
        if prefix in ("E", "S") and start is not None:
            found.add((start, i + 1, label))
            start = None
    return found


def span_f1(gold: list[list[str]], pred: list[list[str]]) -> float:
    g = {(n, *s) for n, tags in enumerate(gold) for s in spans(tags)}
    p = {(n, *s) for n, tags in enumerate(pred) for s in spans(tags)}
    correct = len(g & p)
    return 0.0 if not correct else 2 * correct / (len(g) + len(p))


def decode_spans(
    features: Dataset, examples: Dataset, start: NDArray[np.float32], end: NDArray[np.float32]
) -> dict[str, str]:
    """The best-scoring legal answer span of each example across its overlapping windows."""
    contexts = dict(zip(examples["id"], examples["context"], strict=True))
    best: dict[str, tuple[float, str]] = {}
    for i, feature in enumerate(features):
        offsets, context = feature["offset_mapping"], contexts[feature["example_id"]]
        for s in np.argsort(start[i])[-20:]:
            for e in np.argsort(end[i])[-20:]:
                if offsets[s] is None or offsets[e] is None or e < s or e - s > 30:
                    continue
                score = float(start[i][s] + end[i][e])
                if score > best.get(feature["example_id"], (-np.inf, ""))[0]:
                    best[feature["example_id"]] = (score, context[offsets[s][0] : offsets[e][1]])
    return {key: text for key, (_, text) in best.items()}


def evaluate(
    task: str, names: list[str], features: Dataset, raw: Dataset, output: Any
) -> tuple[dict[str, float], list[Any]]:
    """Scores (when the split has labels) and the predictions in submission form."""
    k = kind(task)
    if k == "qa":
        answers = decode_spans(features, raw, *output.predictions[:2])
        predictions = [{"id": i, "answer": answers.get(i, "")} for i in raw["id"]]
        golds = [a["text"] for a in raw["answers"]]
        if not any(golds):
            return {}, predictions
        em, f1 = zip(
            *(mrc_scores(answers.get(i, ""), g) for i, g in zip(raw["id"], golds, strict=True)),
            strict=True,
        )
        return {"em": 100 * float(np.mean(em)), "f1": 100 * float(np.mean(f1))}, predictions
    if k == "ner":
        pred = output.predictions.argmax(-1)
        keep = output.label_ids != -100
        gold_tags = [
            [names[t] for t in row[m]] for row, m in zip(output.label_ids, keep, strict=True)
        ]
        pred_tags = [[names[t] for t in row[m]] for row, m in zip(pred, keep, strict=True)]
        return {"f1": 100 * span_f1(gold_tags, pred_tags)}, pred_tags
    pred = output.predictions.argmax(-1)
    labels = np.asarray(raw["label"] if k == "cls" else output.label_ids)
    ids = raw["idx"] if "idx" in raw.column_names else raw["id"]
    predictions = [
        {"id": i, "label": names[p] if names else int(p)} for i, p in zip(ids, pred, strict=True)
    ]
    if (labels < 0).all():
        return {}, predictions
    return {"accuracy": 100 * float((pred == labels).mean())}, predictions


# ---------------------------------------------------------------- protocol
@dataclass
class Run:
    learning_rate: float
    seed: int
    dev: dict[str, float]
    test: dict[str, float]
    predictions: list[Any]


def run_task(task: str, model_path: str, config: dict[str, Any], out: Path) -> dict[str, Any]:
    cfg = {**config["defaults"], **config.get("tasks", {}).get(task, {})}
    k, main_metric = kind(task), {"qa": "f1", "ner": "f1"}.get(kind(task), "accuracy")
    tok = AutoTokenizer.from_pretrained(model_path)
    raw, names = load_task(task, config)
    features = featurise(task, raw, tok, names, cfg)
    limit = cfg.get("max_samples")
    raw = DatasetDict(
        {s: d.select(range(min(limit, len(d)))) if limit else d for s, d in raw.items()}
    )
    collator: Any = {
        "cls": DataCollatorWithPadding(tok),
        "ner": DataCollatorForTokenClassification(tok),
        "mc": DataCollatorForMultipleChoice(tok),
        "qa": default_data_collator,
    }[k]
    model_inputs = [*tok.model_input_names, "labels", "start_positions", "end_positions"]
    trainable = {
        s: d.select_columns([c for c in d.column_names if c in model_inputs])
        for s, d in features.items()
    }

    def dev_metrics(output: Any) -> dict[str, float]:
        return evaluate(task, names, features["validation"], raw["validation"], output)[0]

    runs = []
    for lr in cfg["learning_rates"]:
        for seed in cfg["seeds"]:
            model = (
                AUTO[k].from_pretrained(model_path, num_labels=len(names))
                if names
                else AUTO[k].from_pretrained(model_path)
            )
            args = TrainingArguments(
                output_dir=str(out / task / f"lr{lr}-seed{seed}"),
                learning_rate=lr,
                seed=seed,
                per_device_train_batch_size=cfg["batch_size"],
                per_device_eval_batch_size=cfg["batch_size"],
                num_train_epochs=cfg["epochs"],
                warmup_steps=cfg["warmup_ratio"],  # a float below 1 is a ratio of total steps
                weight_decay=cfg.get("weight_decay", 0.01),
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model=main_metric,
                greater_is_better=True,
                remove_unused_columns=False,
                report_to="none",
                fp16=cfg.get("fp16", False),
                use_cpu=cfg.get("use_cpu", False),
            )
            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=trainable["train"],
                eval_dataset=trainable["validation"],
                data_collator=collator,
                compute_metrics=dev_metrics,
                callbacks=[EarlyStoppingCallback(cfg["early_stopping_patience"])],
            )
            trainer.train()
            dev, _ = evaluate(
                task,
                names,
                features["validation"],
                raw["validation"],
                trainer.predict(trainable["validation"]),
            )
            test, predictions = evaluate(
                task, names, features["test"], raw["test"], trainer.predict(trainable["test"])
            )
            runs.append(Run(lr, seed, dev, test, predictions))
            log.info("%s lr=%g seed=%d dev=%s test=%s", task, lr, seed, dev, test)
    by_lr = {lr: [r for r in runs if r.learning_rate == lr] for lr in cfg["learning_rates"]}
    best_lr = max(by_lr, key=lambda lr: statistics.mean(r.dev[main_metric] for r in by_lr[lr]))
    chosen = by_lr[best_lr]
    best = max(chosen, key=lambda r: r.dev[main_metric])
    submission = out / "submission" / f"{task}_predict.json"
    submission.parent.mkdir(parents=True, exist_ok=True)
    submission.write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in best.predictions),
        encoding="utf-8",
    )
    summary = {
        "metric": main_metric,
        "learning_rate": best_lr,
        "dev_mean": statistics.mean(r.dev[main_metric] for r in chosen),
        "dev_std": statistics.pstdev(r.dev[main_metric] for r in chosen),
        "test_mean": statistics.mean(r.test[main_metric] for r in chosen) if best.test else None,
        "runs": [
            {"learning_rate": r.learning_rate, "seed": r.seed, "dev": r.dev, "test": r.test}
            for r in runs
        ],
    }
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True, help="a CNM-BERT checkpoint or any Hub encoder")
    parser.add_argument("--tasks", nargs="*", help="a subset of the config's tasks")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    out = Path(config["output_dir"])
    results = {
        task: run_task(task, args.model, config, out) for task in args.tasks or config["run"]
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    rows = [
        f"| {t} | {r['metric']} | {r['learning_rate']:g} | "
        f"{r['dev_mean']:.2f} ± {r['dev_std']:.2f} | "
        + (f"{r['test_mean']:.2f} |" if r["test_mean"] is not None else "submission file |")
        for t, r in results.items()
    ]
    table = "| Task | Metric | LR | Dev (mean ± std over seeds) | Test |\n|---|---|---|---|---|\n"
    (out / "results.md").write_text(table + "\n".join(rows) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
