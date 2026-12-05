"""Section 3.5 and Appendix D: WWM corruption, aligned structural corruption, Eq. 14, and LAMB."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cnm_bert import CNMBertForMaskedLM, CNMBertTokenizer
from cnm_bert.data import WholeWordMaskCollator, encode_with_words
from cnm_bert.modeling_cnm_bert import FIRST_CHAR_ID, NULL_ID
from cnm_bert.optim import Lamb

from .conftest import SENTENCES

Pair = tuple[CNMBertForMaskedLM, CNMBertTokenizer]


def batch(tokenizer: CNMBertTokenizer, copies: int = 1, seed: int = 0) -> dict[str, torch.Tensor]:
    enc = encode_with_words(SENTENCES * copies, tokenizer, max_length=64)
    features = [{k: v[i] for k, v in enc.items()} for i in range(len(SENTENCES) * copies)]
    return WholeWordMaskCollator(tokenizer, seed=seed)(features)


def test_whole_words_are_masked_within_a_15_percent_budget(cnm: Pair) -> None:
    _, tokenizer = cnm
    enc = encode_with_words(SENTENCES, tokenizer, max_length=64)
    collator = WholeWordMaskCollator(tokenizer, seed=0)
    for word_ids in enc["word_ids"]:
        chosen = set(collator.select(word_ids))
        words = {word_ids[p] for p in chosen}
        assert chosen == {p for p, w in enumerate(word_ids) if w in words}  # whole words only
        assert 1 <= len(chosen) <= max(1, round(0.15 * sum(w >= 0 for w in word_ids)))


def test_80_10_10_and_aligned_structural_corruption(cnm: Pair) -> None:
    _, tokenizer = cnm
    out = batch(tokenizer, copies=400)
    clean = tokenizer(SENTENCES * 400, padding=True, return_tensors="pt")
    selected = out["labels"] != -100
    masked = selected & (out["input_ids"] == tokenizer.mask_token_id)
    kept = selected & (out["input_ids"] == clean["input_ids"])
    replaced = selected & ~masked & ~kept
    n = selected.sum().item()
    assert abs(masked.sum().item() / n - 0.8) < 0.03
    assert abs((replaced.sum().item() + kept.sum().item()) / n - 0.2) < 0.03
    vocab_struct = torch.tensor(tokenizer.vocab_struct_ids())
    assert (out["struct_ids"][masked] == NULL_ID).all()
    assert torch.equal(out["struct_ids"][replaced], vocab_struct[out["input_ids"][replaced]])
    assert torch.equal(out["struct_ids"][kept], clean["struct_ids"][kept])
    assert torch.equal(out["struct_labels"][selected], clean["struct_ids"][selected])
    assert torch.equal(out["struct_ids"][~selected], clean["struct_ids"][~selected])


def test_auxiliary_targets_reach_the_loss_through_the_pretraining_path(cnm: Pair) -> None:
    model, tokenizer = cnm
    out = batch(tokenizer, copies=4)
    assert (out["struct_labels"] >= FIRST_CHAR_ID).any()
    loss = model(**out).loss
    loss.backward()
    assert model.aux_head.weight.grad is not None and model.aux_head.weight.grad.abs().sum() > 0
    assert model.bert.structure.component.weight.grad is not None
    assert model.bert.structure.component.weight.grad.abs().sum() > 0


def test_auxiliary_loss_is_eq_14(cnm: Pair) -> None:
    model, tokenizer = cnm
    out = batch(tokenizer, copies=2)
    structure = model.bert.structure
    expected = []
    for gold in out["struct_labels"][out["struct_labels"] >= FIRST_CHAR_ID].tolist():
        char = torch.tensor([gold - FIRST_CHAR_ID])
        logits = model.aux_head(structure.encode(char))[0]  # g(s_tgt) from the gold tree
        _, components = structure.leaf_components(char)
        expected.append(-F.logsigmoid(logits[components]).mean())  # (1/L_m) sum_l log sigma
    aux = torch.stack(expected).mean()
    torch.testing.assert_close(model.aux_loss(out["struct_labels"]), aux)
    model.eval()
    total = model(**out).loss  # Eq. 15 with lambda = 0.1
    mlm = model(**{k: v for k, v in out.items() if k != "struct_labels"}).loss
    torch.testing.assert_close(total - mlm, 0.1 * aux)


def test_lamb_step_matches_the_update_rule() -> None:
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(5, 3))
    w0 = w.detach().clone()
    w.grad = torch.randn(5, 3)
    Lamb([w], lr=0.1, weight_decay=0.01).step()
    m, v = 0.1 * w.grad, 0.001 * w.grad**2
    update = (m / 0.1) / ((v / 0.001).sqrt() + 1e-6) + 0.01 * w0
    expected = w0 - 0.1 * (w0.norm() / update.norm()) * update
    torch.testing.assert_close(w.detach(), expected)
