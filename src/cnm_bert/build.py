"""Start CNM-BERT from a released BERT checkpoint and a structure table."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, TypeVar

import yaml
from transformers import AutoConfig

from .configuration_cnm_bert import CNMBertConfig
from .ids import load_table, size
from .modeling_cnm_bert import CNMBertModel, CNMBertPreTrainedModel
from .tokenization_cnm_bert import CNMBertTokenizer

ModelT = TypeVar("ModelT", bound=CNMBertPreTrainedModel)


def from_bert(
    model_class: type[ModelT], bert: str, table: str | Path, **overrides: Any
) -> tuple[ModelT, CNMBertTokenizer]:
    """Load ``bert`` (a Hub id or directory) into ``model_class`` with the table's trees.

    Every BERT weight is kept, the MLM head included; the structural pathway is new and starts
    from Identity+Zero fusion, so the structural embedding contributes nothing at step 0.
    """
    components, trees = load_table(table)
    config = CNMBertConfig(
        **{
            **{
                k: v
                for k, v in AutoConfig.from_pretrained(bert).to_dict().items()
                if k != "model_type"
            },
            "num_components": len(components),
            "num_characters": len(trees),
            "num_tree_nodes": sum(size(t) for t in trees.values()),
            **overrides,
        }
    )
    model = model_class.from_pretrained(bert, config=config)
    (model if isinstance(model, CNMBertModel) else model.bert).structure.load_table(
        components, trees
    )
    with tempfile.TemporaryDirectory() as tmp:
        characters = Path(tmp, "characters.txt")
        characters.write_text("".join(sorted(trees)), encoding="utf-8")
        tokenizer = CNMBertTokenizer.from_pretrained(bert, characters_file=str(characters))
    return model, tokenizer


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config; a top-level ``base`` names a file, relative to this one, to extend."""
    config: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    base = config.pop("base", None)
    return _merge(load_config(Path(path).parent / base), config) if base else config


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        nested = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if nested else value
    return merged
