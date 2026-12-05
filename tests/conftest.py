"""Shared fixtures: real BabelStone lines, and a tiny randomly initialised BERT built on the spot.

The tiny BERT is synthetic: its weights are random and its vocabulary is the excerpt's
characters, so tests run offline in seconds. The out-of-vocabulary characters 瀓, 黦 and 湨 are
in the structure table but deliberately left out of its vocabulary.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertForMaskedLM, BertTokenizer

from cnm_bert import CNMBertForMaskedLM, CNMBertTokenizer
from cnm_bert.build import from_bert
from cnm_bert.ids import BabelStone, canonicalise, save_table

DATA = Path(__file__).parent / "data"
OOV = "瀓黦湨"
SENTENCES = [
    "辯論會在北京舉行。",
    "明天天氣很好，我們去公園。",
    "語言學家研究漢字結構。",
    "繭中有蠶。",
]


@pytest.fixture(scope="session")
def babelstone() -> BabelStone:
    return BabelStone.read(DATA / "ids_excerpt.txt")


@pytest.fixture(scope="session")
def table(babelstone: BabelStone, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("structure") / "structure.tsv"
    save_table(path, *canonicalise(babelstone, num_components=120))
    return path


@pytest.fixture(scope="session")
def tiny_bert(babelstone: BabelStone, tmp_path_factory: pytest.TempPathFactory) -> str:
    """A synthetic two-layer BERT checkpoint with a vocabulary of the excerpt's characters."""
    path = tmp_path_factory.mktemp("tiny-bert")
    chars = sorted(set(babelstone.candidates) - set(OOV)) + list("，。ab")
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *chars])}
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    BertForMaskedLM(config).save_pretrained(path)
    BertTokenizer(vocab=vocab).save_pretrained(path)
    return str(path)


@pytest.fixture()
def cnm(tiny_bert: str, table: Path) -> tuple[CNMBertForMaskedLM, CNMBertTokenizer]:
    torch.manual_seed(0)
    return from_bert(CNMBertForMaskedLM, tiny_bert, table, struct_dim=16)
