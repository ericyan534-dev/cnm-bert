"""Build the pre-training corpus of Section 4.2: Chinese Wikipedia plus filtered CommonCrawl.

Each document is split into paragraphs; a paragraph is kept when, after HTML removal, it is
long enough, mostly Han characters, and not an exact duplicate of one already kept. Sources
stream in order until the token budget (one token per character) is spent.

    python scripts/prepare_corpus.py --config configs/corpus.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import html
import logging
import os
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from datasets import load_dataset

from cnm_bert.build import load_config

TAG = re.compile(r"<[^>]+>|&[a-zA-Z]+;|https?://\S+")
log = logging.getLogger("prepare_corpus")


def han_ratio(text: str) -> float:
    han = sum(unicodedata.name(c, "").startswith("CJK UNIFIED IDEOGRAPH") for c in text)
    return han / max(1, len(text))


def clean(documents: Iterable[str], min_chars: int, min_han_ratio: float) -> Iterator[str]:
    """HTML removal, non-Chinese filtering and exact deduplication of paragraphs."""
    seen: set[bytes] = set()
    for document in documents:
        for paragraph in html.unescape(TAG.sub(" ", document)).splitlines():
            text = " ".join(paragraph.split())
            if len(text) < min_chars or han_ratio(text) < min_han_ratio:
                continue
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            if digest not in seen:
                seen.add(digest)
                yield text


def stream(source: dict[str, Any]) -> Iterator[str]:
    if "files" in source:
        for path in source["files"]:
            yield from Path(path).read_text(encoding="utf-8").split("\n\n")
        return
    dataset = load_dataset(
        source["path"],
        source.get("name"),
        data_files=source.get("data_files"),
        split=source.get("split", "train"),
        streaming=True,
    )
    for row in dataset:
        yield row[source.get("field", "text")]


def main(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args(argv).config)
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    budget, every = int(config["max_tokens"]), int(config.get("validation_every", 1000))
    documents = (doc for source in config["sources"] for doc in stream(source))
    counts = {"train": 0, "validation": 0, "tokens": 0}
    with (
        open(out / "train.txt", "w", encoding="utf-8") as train,
        open(out / "validation.txt", "w", encoding="utf-8") as validation,
    ):
        for i, text in enumerate(clean(documents, config["min_chars"], config["min_han_ratio"])):
            split = "validation" if (i + 1) % every == 0 else "train"
            (validation if split == "validation" else train).write(text + "\n")
            counts[split] += 1
            counts["tokens"] += len(text)
            if counts["tokens"] >= budget:
                break
    log.info("%s", counts)
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
    logging.shutdown()
    os._exit(0)  # a stream abandoned mid-download would otherwise block exit in Arrow's pool
