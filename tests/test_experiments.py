"""Every experiment command, end to end on synthetic inputs and the synthetic tiny BERT.

These runs check that each pipeline executes and writes its outputs; the numbers they produce
come from random weights and synthetic data and mean nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import benchmark
import build_structure
import draw_tree
import finetune
import prepare_corpus
import pretrain
import probe_ccd
import pytest
import yaml
from datasets import ClassLabel, Dataset, DatasetDict

from cnm_bert import CNMBertForMaskedLM
from cnm_bert.build import from_bert, load_config

from .conftest import DATA, SENTENCES

ROOT = Path(__file__).parents[1]


def write(path: Path, config: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture()
def checkpoint(tiny_bert: str, table: Path, tmp_path: Path) -> str:
    model, tokenizer = from_bert(CNMBertForMaskedLM, tiny_bert, table, struct_dim=16)
    model.save_pretrained(tmp_path / "cnm")
    tokenizer.save_pretrained(tmp_path / "cnm")
    return str(tmp_path / "cnm")


def test_config_inheritance_merges_nested_keys() -> None:
    config = load_config(ROOT / "configs/pretrain/loss-only.yaml")
    assert config["model"]["config"]["fuse_structure"] is False
    assert config["model"]["config"]["aux_loss_weight"] == 0.1
    assert config["training"]["max_steps"] == 1_000_000 and config["optimizer"] == "lamb"


def test_configs_carry_table_6() -> None:
    base = load_config(ROOT / "configs/pretrain/base.yaml")
    t, d, m = base["training"], base["data"], base["model"]
    assert base["optimizer"] == "lamb" and t["learning_rate"] == 1e-4 and t["weight_decay"] == 0.01
    schedule = (t["max_steps"], t["warmup_steps"], t["effective_batch_size"])
    assert schedule == (1_000_000, 10_000, 256)
    assert t["fp16"] is True and t["max_grad_norm"] == 1.0
    assert (d["max_length"], d["mlm_probability"], d["whole_word_mask"]) == (512, 0.15, True)
    assert m["init_from"] == "bert-base-chinese" and m["config"]["struct_dim"] == 256
    assert (m["config"]["num_operators"], m["config"]["max_tree_depth"]) == (16, 6)
    assert m["config"]["aux_loss_weight"] == 0.1
    large = load_config(ROOT / "configs/pretrain/large.yaml")
    assert large["model"]["init_from"] == "hfl/chinese-roberta-wwm-ext-large"
    assert large["training"]["effective_batch_size"] == 512
    ablations = {
        "baseline-wwm": (False, 0.0, "tree"),
        "structure-only": (True, 0.0, "tree"),
        "loss-only": (False, 0.1, "tree"),
        "flat-fusion": (True, 0.1, "flat"),
    }
    for name, expected in ablations.items():
        c = load_config(ROOT / f"configs/pretrain/{name}.yaml")["model"]["config"]
        assert (c["fuse_structure"], c["aux_loss_weight"], c["structure_encoder"]) == expected
    bert = load_config(ROOT / "configs/pretrain/baseline-bert.yaml")
    assert bert["data"]["whole_word_mask"] is False
    ft = load_config(ROOT / "configs/finetune/clue.yaml")
    assert ft["defaults"]["learning_rates"] == [1e-5, 2e-5, 3e-5, 5e-5]
    assert ft["defaults"]["seeds"] == [42, 43, 44, 45, 46]
    assert (ft["defaults"]["batch_size"], ft["defaults"]["warmup_ratio"]) == (32, 0.1)
    assert ft["tasks"]["iflytek"]["batch_size"] == 16 and ft["tasks"]["cluewsc2020"]["epochs"] == 10
    assert len(ft["run"]) == 12


def test_build_structure_checks_the_pinned_file(tmp_path: Path) -> None:
    import hashlib

    excerpt = DATA / "ids_excerpt.txt"
    digest = hashlib.sha256(excerpt.read_bytes()).hexdigest()
    stats = build_structure.main(
        [
            "--ids-file",
            str(excerpt),
            "--sha256",
            digest,
            "--output",
            str(tmp_path / "s.tsv"),
            "--num-components",
            "120",
        ]
    )
    assert stats["with_tree"] + stats["to_s_unk"] == stats["characters"]
    with pytest.raises(SystemExit):
        build_structure.main(["--ids-file", str(excerpt), "--output", str(tmp_path / "s.tsv")])


def test_prepare_corpus_filters_and_deduplicates(tmp_path: Path) -> None:
    source = tmp_path / "docs.txt"
    source.write_text(
        "<p>北京是中國的首都。</p>\n北京是中國的首都。\nEnglish only line here.\n\n"
        "語言學家研究漢字結構。",
        encoding="utf-8",
    )
    config = write(
        tmp_path / "c.yaml",
        {
            "output_dir": str(tmp_path / "out"),
            "max_tokens": 10_000,
            "min_chars": 5,
            "min_han_ratio": 0.5,
            "validation_every": 2,
            "sources": [{"files": [str(source)]}],
        },
    )
    counts = prepare_corpus.main(["--config", str(config)])
    lines = (tmp_path / "out/train.txt").read_text(encoding="utf-8").splitlines()
    lines += (tmp_path / "out/validation.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == ["北京是中國的首都。", "語言學家研究漢字結構。"]
    assert counts["tokens"] == sum(map(len, lines))


def test_pretrain_reads_its_config_and_saves_a_loadable_checkpoint(
    tiny_bert: str, table: Path, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(SENTENCES * 8), encoding="utf-8")
    base = load_config(ROOT / "configs/pretrain/smoke.yaml")
    base["model"].update(init_from=tiny_bert, structure=str(table))
    base["model"]["config"]["struct_dim"] = 16
    base["data"].update(train_file=str(corpus), validation_file=str(corpus))
    base["training"].update(
        output_dir=str(tmp_path / "out"), use_cpu=True, max_steps=2, eval_steps=2, save_steps=2
    )
    metrics = pretrain.main(["--config", str(write(tmp_path / "p.yaml", base))])
    assert metrics["eval_loss"] > 0
    assert (tmp_path / "out/final/characters.txt").exists()
    reloaded = CNMBertForMaskedLM.from_pretrained(tmp_path / "out/final")
    assert reloaded.bert.structure.char_offsets[-1] > 0


def test_effective_batch_size_sets_gradient_accumulation() -> None:
    args = pretrain.training_arguments(
        {
            "output_dir": "x",
            "per_device_train_batch_size": 32,
            "effective_batch_size": 256,
            "use_cpu": True,
        }
    )
    assert args.gradient_accumulation_steps == 8
    with pytest.raises(ValueError):
        pretrain.training_arguments(
            {"output_dir": "x", "per_device_train_batch_size": 3, "effective_batch_size": 256}
        )


def synthetic_clue(task: str) -> DatasetDict:
    """A synthetic stand-in for the Hub's clue/clue tables, with the same columns."""
    pairs = [("明天在北京", "語言學家"), ("研究漢字", "結構")] * 8
    if task == "afqmc":
        rows = [
            {"sentence1": a, "sentence2": b, "label": i % 2, "idx": i}
            for i, (a, b) in enumerate(pairs)
        ]
        test = [{**r, "label": -1} for r in rows]
        features = {"label": ClassLabel(names=["0", "1"])}
    elif task == "cmrc2018":
        rows = [
            {
                "id": str(i),
                "context": "語言學家在北京研究漢字結構。",
                "question": "誰研究漢字？",
                "answers": {"text": ["語言學家"], "answer_start": [0]},
            }
            for i in range(16)
        ]
        test, features = rows, {}
    else:  # c3
        rows = [
            {
                "id": i,
                "context": ["明天在北京。"],
                "question": "在哪裡？",
                "choice": ["北京", "公園"],
                "answer": "北京",
            }
            for i in range(16)
        ]
        test, features = rows, {}

    def table(r: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(r)
        return (
            ds.cast_column("label", features["label"])
            if features and min(x["label"] for x in r) >= 0
            else ds
        )

    out = DatasetDict(
        {"train": table(rows), "validation": table(rows), "test": Dataset.from_list(test)}
    )
    if features:
        out["test"] = out["test"].cast_column("label", out["test"].features["label"])
    return out


@pytest.mark.parametrize("task", ["afqmc", "cmrc2018", "c3", "weibo"])
def test_finetune_protocol_writes_results_and_submission(
    task: str, checkpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(finetune, "load_dataset", lambda _name, t: synthetic_clue(t))
    config = load_config(ROOT / "configs/finetune/smoke.yaml")
    config.update(output_dir=str(tmp_path / "ft"), ner_data={"weibo": str(DATA / "ner_synthetic")})
    config["defaults"].update(
        learning_rates=[1e-3, 5e-4], seeds=[1, 2], max_length=32, doc_stride=8, use_cpu=True
    )
    results = finetune.main(
        [
            "--config",
            str(write(tmp_path / "f.yaml", config)),
            "--model",
            checkpoint,
            "--tasks",
            task,
        ]
    )
    summary = results[task]
    assert len(summary["runs"]) == 4 and summary["learning_rate"] in (1e-3, 5e-4)
    assert (tmp_path / "ft/submission" / f"{task}_predict.json").exists()
    assert task in (tmp_path / "ft/results.md").read_text(encoding="utf-8")


def test_clue_inputs() -> None:
    assert finetune.clue_text("csl", {"keyword": ["北京", "漢字"], "abst": "摘要"}) == (
        "北京；漢字",
        "摘要",
    )
    row = {
        "text": "張三說他很好",
        "target": {"span1_index": 0, "span1_text": "張三", "span2_index": 3, "span2_text": "他"},
    }
    assert finetune.clue_text("cluewsc2020", row) == ("_張三_說[他]很好", None)


def test_mrc_and_ner_metrics() -> None:
    assert finetune.mrc_scores("北京。", ["北京"]) == (1.0, 1.0)
    em, f1 = finetune.mrc_scores("在北京", ["北京市"])
    assert em == 0.0 and f1 == pytest.approx(2 * 2 / 6)
    assert finetune.spans(["B-LOC", "I-LOC", "O", "S-PER", "B-ORG", "M-ORG", "E-ORG"]) == {
        (0, 2, "LOC"),
        (3, 4, "PER"),
        (4, 7, "ORG"),
    }
    assert finetune.span_f1([["B-LOC", "I-LOC"]], [["B-LOC", "O"]]) == 0.0


def test_probe_reports_every_split_including_oov(checkpoint: str, tmp_path: Path) -> None:
    config = load_config(ROOT / "configs/probe/smoke.yaml")
    config.update(
        data=str(DATA / "ccd_synthetic.jsonl"), output_dir=str(tmp_path / "probe"), epochs=2
    )
    results = probe_ccd.main(
        ["--config", str(write(tmp_path / "c.yaml", config)), "--model", checkpoint]
    )
    assert set(results) == {"iid", "long_tail", "oov"}
    assert results["oov"]["characters"] == 3  # 瀓, 黦 and 湨 are [UNK] for the tiny vocabulary
    assert json.loads((tmp_path / "probe/results.json").read_text())["iid"]["stroke_count_mae"] >= 0


def test_probe_metrics() -> None:
    assert probe_ccd.set_f1([{"日", "月"}], [{"日"}]) == pytest.approx(100 * 2 / 3)
    assert probe_ccd.sequence_f1(["一丨"], ["丨一"]) == 100.0


def test_benchmark_counts_parameters_and_times_both_models(
    tiny_bert: str, table: Path, tmp_path: Path
) -> None:
    result = benchmark.main(
        [
            "--bert",
            tiny_bert,
            "--structure",
            str(table),
            "--batch-size",
            "2",
            "--length",
            "16",
            "--steps",
            "1",
            "--device",
            "cpu",
            "--output",
            str(tmp_path / "b.json"),
        ]
    )
    p = result["parameters"]
    assert p["binary MLP"] == 3 * 256 * 256 + 256 and p["ternary MLP"] == 4 * 256 * 256 + 256
    assert p["operator table"] == 16 * 256 and p["special embeddings"] == 2 * 256
    assert result["bert_samples_per_second"] > 0 and result["cnm_samples_per_second"] > 0


def test_draw_tree_writes_an_svg(table: Path, tmp_path: Path) -> None:
    out = draw_tree.main(["繭", "--structure", str(table), "--output", str(tmp_path / "t.svg")])
    svg = out.read_text(encoding="utf-8")
    assert svg.startswith("<svg") and "繭" in svg and "⿱" in svg
