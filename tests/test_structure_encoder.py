"""Eqs. 1-4: the batched Tree-MLP against a direct recursive implementation of the equations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from cnm_bert import CNMBertConfig
from cnm_bert.ids import OPERATORS, Tree, depth, from_ids, leaves, load_table, size
from cnm_bert.modeling_cnm_bert import StructureEncoder


def encoder(table: Path, **overrides: Any) -> tuple[StructureEncoder, list[str], dict[str, Tree]]:
    components, trees = load_table(table)
    config = CNMBertConfig(
        struct_dim=8,
        num_components=len(components),
        num_characters=len(trees),
        num_tree_nodes=sum(size(t) for t in trees.values()),
        **overrides,
    )
    torch.manual_seed(0)
    module = StructureEncoder(config)
    for p in module.parameters():
        torch.nn.init.normal_(p)  # random, non-trivial weights everywhere
    module.load_table(components, trees)
    return module, components, trees


def reference(module: StructureEncoder, components: list[str], tree: Tree) -> Tensor:
    """Eqs. 1-4 written out recursively, one node at a time."""
    if isinstance(tree, str):
        leaf: Tensor = module.leaf_norm(module.component(torch.tensor(components.index(tree))))
        return leaf  # Eq. 1
    kids = [reference(module, components, child) for child in tree[1]]
    h_cat = torch.cat([module.operator(torch.tensor(OPERATORS.index(tree[0]))), *kids])  # Eq. 2
    w_k = module.compose[str(len(kids))]
    node: Tensor = module.node_norm(F.gelu(w_k(h_cat)) + torch.stack(kids).mean(0))  # Eq. 3
    return node


def test_batched_encoder_equals_the_recursion_for_every_character(table: Path) -> None:
    module, components, trees = encoder(table)
    chars = sorted(trees)
    assert max(depth(t) for t in trees.values()) >= 3  # the excerpt reaches below depth 1
    batched = module.encode(torch.arange(len(chars)))
    expected = torch.stack([reference(module, components, trees[c]) for c in chars])  # Eq. 4
    torch.testing.assert_close(batched, expected)


def test_every_leaf_of_a_deep_tree_receives_gradient(table: Path) -> None:
    module, components, trees = encoder(table)
    char = max(trees, key=lambda c: depth(trees[c]))
    module.encode(torch.tensor([sorted(trees).index(char)])).sum().backward()
    grad = module.component.weight.grad
    assert grad is not None
    assert all(grad[components.index(x)].abs().sum() > 0 for x in leaves(trees[char]))


def test_flat_ablation_is_the_mean_of_leaf_states(table: Path) -> None:
    module, components, trees = encoder(table, structure_encoder="flat")
    chars = sorted(trees)
    expected = torch.stack(
        [
            torch.stack([reference(module, components, x) for x in leaves(trees[c])]).mean(0)
            for c in chars
        ]
    )
    torch.testing.assert_close(module.encode(torch.arange(len(chars))), expected)


def test_operator_and_order_separate_characters_that_flat_fusion_merges(tmp_path: Path) -> None:
    path = tmp_path / "t.tsv"
    path.write_text("日木\n杲\t⿱日木\n杳\t⿱木日\n", encoding="utf-8")
    tree_module, *_ = encoder(path)
    flat_module, *_ = encoder(path, structure_encoder="flat")
    both = torch.tensor([0, 1])
    assert not torch.allclose(*tree_module.encode(both))
    torch.testing.assert_close(*flat_module.encode(both))
    assert from_ids("⿱日木") != from_ids("⿱木日")


def test_forward_runs_the_tree_once_per_unique_character(table: Path) -> None:
    module, *_ = encoder(table)
    struct_ids = torch.tensor([[0, 2, 3, 2, 1], [2, 3, 0, 0, 1]])
    out = module(struct_ids)
    torch.testing.assert_close(out[0, 1], out[1, 0])
    torch.testing.assert_close(out[0, 0], module.special[0])  # s_null
    torch.testing.assert_close(out[0, 4], module.special[1])  # s_unk
    torch.testing.assert_close(out[0, 2], module.encode(torch.tensor([1]))[0])
