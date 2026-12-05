"""Eqs. 5-6, Identity+Zero initialisation, structure for [UNK] characters, HF integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from cnm_bert import CNMBertForMaskedLM, CNMBertTokenizer
from cnm_bert.build import from_bert
from cnm_bert.modeling_cnm_bert import NULL_ID, UNK_ID

from .conftest import OOV, SENTENCES

Pair = tuple[CNMBertForMaskedLM, CNMBertTokenizer]


def test_identity_zero_fusion_survives_construction_and_loading(cnm: Pair) -> None:
    model, _ = cnm
    d = model.config.hidden_size
    for m in (model, CNMBertForMaskedLM(model.config)):
        w = m.bert.fusion.weight
        assert torch.equal(w[:, :d], torch.eye(d)) and not w[:, d:].any()
        assert not m.bert.fusion.bias.any()


def test_structure_has_no_effect_at_initialisation(cnm: Pair) -> None:
    model, tokenizer = cnm
    model.eval()
    enc = tokenizer(SENTENCES, padding=True, return_tensors="pt")
    with torch.no_grad():
        a = model(**enc).logits
        b = model(**{**enc, "struct_ids": torch.full_like(enc["struct_ids"], UNK_ID)}).logits
    torch.testing.assert_close(a, b)


def test_embedding_interface_follows_eqs_5_and_6(cnm: Pair) -> None:
    model, tokenizer = cnm
    model.eval()
    torch.nn.init.normal_(model.bert.fusion.weight, std=0.1)
    enc = tokenizer(SENTENCES[:1], return_tensors="pt")
    emb = model.bert.embeddings
    e_tok = emb.word_embeddings(enc["input_ids"])
    s_x = model.bert.structure(enc["struct_ids"])
    f = model.bert.fusion
    z = f.norm(torch.cat([e_tok, s_x], -1) @ f.weight.T + f.bias)  # Eq. 5
    p = emb.position_embeddings(torch.arange(e_tok.size(1)))
    g = emb.token_type_embeddings(enc["token_type_ids"])
    expected = emb.LayerNorm(z + p + g)  # Eq. 6, then BERT's LayerNorm
    captured: dict[str, torch.Tensor] = {}
    hook = emb.register_forward_hook(lambda _m, _i, out: captured.setdefault("e", out))
    with torch.no_grad():
        model(**enc)
    hook.remove()
    torch.testing.assert_close(captured["e"], expected)


def test_struct_ids_come_from_the_raw_string(cnm: Pair) -> None:
    _, tokenizer = cnm
    enc = tokenizer(f"明{OOV[0]}a。在", return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    assert tokens == ["[CLS]", "明", "[UNK]", "a", "。", "在", "[SEP]"]
    ids = enc["struct_ids"][0].tolist()
    assert ids[2] == tokenizer.struct_id(OOV[0]) >= 2  # the [UNK] position keeps its own tree
    assert ids[1] == tokenizer.struct_id("明") >= 2
    assert [ids[0], ids[3], ids[4], ids[6]] == [NULL_ID] * 4  # [CLS], Latin, punctuation, [SEP]
    assert ids[5] == UNK_ID  # Han without a canonical tree


def test_different_oov_characters_get_different_inputs(cnm: Pair) -> None:
    model, tokenizer = cnm
    torch.nn.init.normal_(model.bert.fusion.weight, std=0.1)
    model.eval()
    enc = tokenizer(list(OOV), padding=True, return_tensors="pt")
    assert (enc["input_ids"][:, 1] == tokenizer.unk_token_id).all()
    with torch.no_grad():
        h = model.bert(**enc).last_hidden_state[:, 1]
    assert not torch.allclose(h[0], h[1]) and not torch.allclose(h[1], h[2])


def test_pairs_padding_and_overflow_keep_struct_ids_aligned(cnm: Pair) -> None:
    _, tokenizer = cnm
    enc = tokenizer(["明天", "語言學家"], ["在北京", "研究"], padding=True)
    for ids, struct in zip(enc["input_ids"], enc["struct_ids"], strict=True):
        assert len(ids) == len(struct)
    padded = tokenizer.pad([tokenizer("明天"), tokenizer("語言學家研究")], return_tensors="pt")
    assert padded["struct_ids"].shape == padded["input_ids"].shape
    assert padded["struct_ids"][0, -1] == NULL_ID
    windows = tokenizer(
        "研究",
        "明天天氣很好" * 3,
        truncation="only_second",
        max_length=12,
        stride=2,
        return_overflowing_tokens=True,
    )
    assert len(windows["struct_ids"]) == len(windows["input_ids"]) > 1


def test_missing_struct_ids_is_an_error(cnm: Pair) -> None:
    model, tokenizer = cnm
    enc = tokenizer(SENTENCES[:1], return_tensors="pt")
    del enc["struct_ids"]
    with pytest.raises(ValueError, match="struct_ids"):
        model(**enc)


def test_save_and_reload_through_the_auto_classes(cnm: Pair, tmp_path: Path) -> None:
    model, tokenizer = cnm
    torch.nn.init.normal_(model.bert.fusion.weight, std=0.1)
    model.eval()
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    loaded_tok = AutoTokenizer.from_pretrained(tmp_path)
    loaded = AutoModelForMaskedLM.from_pretrained(tmp_path).eval()
    assert isinstance(loaded_tok, CNMBertTokenizer) and isinstance(loaded, CNMBertForMaskedLM)
    enc = tokenizer(SENTENCES, padding=True, return_tensors="pt")
    assert torch.equal(
        loaded_tok(SENTENCES, padding=True, return_tensors="pt")["struct_ids"], enc["struct_ids"]
    )
    with torch.no_grad():
        torch.testing.assert_close(loaded(**enc).logits, model(**enc).logits)
    assert AutoModel.from_pretrained(tmp_path).__class__.__name__ == "CNMBertModel"


@pytest.mark.parametrize(
    "auto",
    [
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoModelForQuestionAnswering,
    ],
)
def test_task_heads_accept_tokenizer_output(cnm: Pair, tmp_path: Path, auto: Any) -> None:
    model, tokenizer = cnm
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    head = auto.from_pretrained(tmp_path)
    out = head(**tokenizer(SENTENCES, padding=True, return_tensors="pt"))
    assert out[0].shape[0] == len(SENTENCES)


def test_multiple_choice_head_reshapes_struct_ids(cnm: Pair, tmp_path: Path) -> None:
    model, tokenizer = cnm
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    head = AutoModelForMultipleChoice.from_pretrained(tmp_path)
    enc = tokenizer(
        ["明天"] * 4, ["在北京", "研究", "漢字", "結構"], padding=True, return_tensors="pt"
    )
    batch = {k: v.unsqueeze(0) for k, v in enc.items()}
    assert head(**batch, labels=torch.tensor([1])).logits.shape == (1, 4)


def test_parameter_counts_follow_appendix_c(cnm: Pair) -> None:
    model, _ = cnm
    d_s, d = model.config.struct_dim, model.config.hidden_size
    structure = model.bert.structure
    assert sum(p.numel() for p in structure.compose["2"].parameters()) == 3 * d_s * d_s + d_s
    assert sum(p.numel() for p in structure.compose["3"].parameters()) == 4 * d_s * d_s + d_s
    assert structure.operator.weight.shape == (16, d_s)
    assert structure.special.shape == (2, d_s)
    assert model.bert.fusion.weight.shape == (d, d + d_s)


def test_loss_only_ablation_leaves_the_encoder_input_untouched(tiny_bert: str, table: Path) -> None:
    model, tokenizer = from_bert(
        CNMBertForMaskedLM, tiny_bert, table, struct_dim=16, fuse_structure=False
    )
    enc = tokenizer(SENTENCES, padding=True, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        a = model(**enc).logits
        b = model(**{k: v for k, v in enc.items() if k != "struct_ids"}).logits
    torch.testing.assert_close(a, b)


def test_parity_variant_without_eq_5_layernorm_reproduces_bert(tiny_bert: str, table: Path) -> None:
    from transformers import BertForMaskedLM

    model, tokenizer = from_bert(CNMBertForMaskedLM, tiny_bert, table, fusion_layernorm=False)
    bert = BertForMaskedLM.from_pretrained(tiny_bert).eval()
    enc = tokenizer(SENTENCES, padding=True, return_tensors="pt")
    with torch.no_grad():
        cnm_logits = model.eval()(**enc).logits
        bert_logits = bert(**{k: v for k, v in enc.items() if k != "struct_ids"}).logits
    torch.testing.assert_close(cnm_logits, bert_logits)
