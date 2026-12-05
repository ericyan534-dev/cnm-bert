"""Whole-word masking over Jieba words with aligned structural corruption (Appendix D)."""

from __future__ import annotations

import random
from typing import Any

import jieba
import torch
from torch import Tensor

from .modeling_cnm_bert import NULL_ID
from .tokenization_cnm_bert import CNMBertTokenizer

jieba.setLogLevel(60)


def encode_with_words(
    texts: list[str], tokenizer: CNMBertTokenizer, max_length: int
) -> dict[str, list[list[int]]]:
    """Tokenise lines and attach each token's Jieba word index (-1 for special tokens)."""
    enc = tokenizer(texts, truncation=True, max_length=max_length, return_offsets_mapping=True)
    word_ids = []
    for text, offsets in zip(texts, enc.pop("offset_mapping"), strict=True):
        word_of_char = [i for i, w in enumerate(jieba.lcut(text)) for _ in w]
        word_ids.append([word_of_char[s] if e > s else -1 for s, e in offsets])
    return {**enc, "word_ids": word_ids}


class WholeWordMaskCollator:
    """Pads a batch and corrupts 15% of its tokens, whole words at a time, 80/10/10.

    The structure id follows the corrupted token: ``[MASK]`` gets s_null, a random token gets
    that token's structure and a kept token keeps its own. ``labels`` and ``struct_labels``
    carry the gold token and gold structure id at corrupted positions and -100 elsewhere.
    """

    def __init__(
        self,
        tokenizer: CNMBertTokenizer,
        mlm_probability: float = 0.15,
        whole_word: bool = True,
        seed: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.whole_word = whole_word
        self.rng = random.Random(seed)
        self.vocab_struct = torch.tensor(tokenizer.vocab_struct_ids())

    def select(self, word_ids: list[int]) -> list[int]:
        """Positions to corrupt: whole words in random order until the 15% budget is spent."""
        groups: dict[int, list[int]] = {}
        for pos, word in enumerate(word_ids):
            if word >= 0:
                groups.setdefault(word if self.whole_word else pos, []).append(pos)
        budget = max(1, round(sum(map(len, groups.values())) * self.mlm_probability))
        chosen: list[int] = []
        for group in self.rng.sample(list(groups.values()), len(groups)):
            if len(chosen) + len(group) <= budget:
                chosen += group
        return chosen

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Tensor]:
        words = [f.pop("word_ids") for f in features]
        batch = self.tokenizer.pad(features, return_tensors="pt")
        input_ids, struct_ids = batch["input_ids"], batch["struct_ids"]
        selected = torch.zeros_like(input_ids, dtype=torch.bool)
        for row, word_ids in enumerate(words):
            selected[row, self.select(word_ids)] = True
        labels = torch.where(selected, input_ids, -100)
        struct_labels = torch.where(selected, struct_ids, -100)
        generator = torch.Generator().manual_seed(self.rng.getrandbits(63))
        draw = torch.rand(input_ids.shape, generator=generator)
        to_mask, to_random = selected & (draw < 0.8), selected & (draw >= 0.8) & (draw < 0.9)
        random_tokens = torch.randint(len(self.vocab_struct), input_ids.shape, generator=generator)
        input_ids = torch.where(to_mask, self.tokenizer.mask_token_id, input_ids)
        input_ids = torch.where(to_random, random_tokens, input_ids)
        struct_ids = torch.where(to_mask, NULL_ID, struct_ids)
        struct_ids = torch.where(to_random, self.vocab_struct[random_tokens], struct_ids)
        return {
            **batch,
            "input_ids": input_ids,
            "struct_ids": struct_ids,
            "labels": labels,
            "struct_labels": struct_labels,
        }
