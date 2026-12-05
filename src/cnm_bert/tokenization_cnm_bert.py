"""BERT's tokenizer plus ``struct_ids`` computed from the raw string (Section 3.1).

The structure id of a position comes from the character the token covers in the input text,
read through the offset mapping. A character that BERT maps to ``[UNK]`` therefore keeps its
own tree.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from typing import Any

from transformers import BatchEncoding, BertTokenizer

from .modeling_cnm_bert import FIRST_CHAR_ID, NULL_ID, UNK_ID


class CNMBertTokenizer(BertTokenizer):
    vocab_files_names = {  # noqa: RUF012
        **BertTokenizer.vocab_files_names,
        "characters_file": "characters.txt",
    }
    model_input_names = [  # noqa: RUF012
        "input_ids",
        "token_type_ids",
        "attention_mask",
        "struct_ids",
    ]

    def __init__(self, *args: Any, characters_file: str | None = None, **kwargs: Any) -> None:
        """``characters_file`` lists the structure table's characters in codepoint order."""
        super().__init__(*args, **kwargs)
        text = Path(characters_file).read_text(encoding="utf-8") if characters_file else ""
        self.characters = "".join(text.split())
        self._char_ids = {c: i + FIRST_CHAR_ID for i, c in enumerate(self.characters)}

    def struct_id(self, span: str) -> int:
        """s_x for a one-character Han span, s_unk for Han without a tree, s_null otherwise."""
        if len(span) == 1 and span in self._char_ids:
            return self._char_ids[span]
        is_han = len(span) == 1 and unicodedata.name(span, "").startswith("CJK UNIFIED IDEOGRAPH")
        return UNK_ID if is_han else NULL_ID

    def vocab_struct_ids(self) -> list[int]:
        """The structure id of every vocabulary token, for random replacement during masking."""
        vocab = self.get_vocab()
        ids = [NULL_ID] * len(vocab)
        for token, index in vocab.items():
            ids[index] = self.struct_id(token)
        return ids

    def _encode_plus(  # type: ignore[override]
        self, text: Any, text_pair: Any = None, **kwargs: Any
    ) -> BatchEncoding:
        keep_offsets = kwargs.pop("return_offsets_mapping", False)
        tensor_type = kwargs.pop("return_tensors", None)
        split = kwargs.get("is_split_into_words", False)
        enc = super()._encode_plus(text, text_pair, return_offsets_mapping=True, **kwargs)
        batched = isinstance(text, (list, tuple)) and (
            not split or isinstance(text[0], (list, tuple))
        )
        samples = enc.get("overflow_to_sample_mapping", list(range(len(enc.encodings or []))))
        rows = []
        for encoding, sample in zip(enc.encodings or [], samples, strict=True):
            row = []
            for (start, end), seq, word in zip(
                encoding.offsets, encoding.sequence_ids, encoding.word_ids, strict=True
            ):
                source = (text, text_pair)[seq] if seq is not None else None
                source = source[sample] if source is not None and batched else source
                source = source[word] if source is not None and split else source
                row.append(self.struct_id(source[start:end]) if source is not None else NULL_ID)
            rows.append(row)
        unbatched = not batched and "overflow_to_sample_mapping" not in enc
        enc["struct_ids"] = rows[0] if unbatched else rows
        if not keep_offsets:
            del enc["offset_mapping"]
        enc.convert_to_tensors(
            tensor_type, prepend_batch_axis=unbatched and tensor_type is not None
        )
        return enc

    def _pad(self, encoded_inputs: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        struct = encoded_inputs.pop("struct_ids", None)
        length = len(encoded_inputs[self.model_input_names[0]])
        padded: dict[str, Any] = super()._pad(encoded_inputs, *args, **kwargs)
        if struct is not None:
            extra = [NULL_ID] * (len(padded[self.model_input_names[0]]) - length)
            right = (kwargs.get("padding_side") or self.padding_side) == "right"
            padded["struct_ids"] = list(struct) + extra if right else extra + list(struct)
        return padded

    def save_pretrained(  # type: ignore[override]
        self, save_directory: str | os.PathLike[str], **kwargs: Any
    ) -> tuple[str, ...]:
        files = super().save_pretrained(save_directory, **kwargs)
        path = os.path.join(save_directory, self.vocab_files_names["characters_file"])
        Path(path).write_text(self.characters + "\n", encoding="utf-8")
        return (*files, path)
