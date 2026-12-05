"""Appendix B: candidate filters, the Eq. 7 selection key, alias resolution and determinism."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from cnm_bert.ids import (
    OPERATORS,
    BabelStone,
    Rejected,
    canonicalise,
    depth,
    from_ids,
    leaves,
    load_table,
    postorder_operators,
    save_table,
    selection_key,
    to_ids,
)

from .conftest import DATA


def test_prefix_ids_round_trip() -> None:
    tree = from_ids("⿲⿱立十⿳亠二口⿱立十")
    assert depth(tree) == 2 and leaves(tree) == list("立十亠二口立十")
    assert to_ids(tree) == "⿲⿱立十⿳亠二口⿱立十"


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        ("⿰木", "phi_pua"),
        ("⿼{50}一", "phi_ops: non-standard operator"),
        ("〾⿻一乚", "non-standard marker"),
        ("⿱？木", "phi_leaves: unrepresentable component"),
        ("⿱{5}木", "phi_leaves: alias that resolves to ？"),
        ("⿰木", "truncated sequence"),
    ],
)
def test_filters_reject(ids: str, reason: str) -> None:
    source = BabelStone({"X": [ids]}, {"{5}": "？", "{50}": "？"})
    assert list(source.local_parses("X")) == [], reason


def test_alias_resolution_and_alias_cycle() -> None:
    source = BabelStone(
        {"X": ["⿱{1}木"], "Y": ["⿱{2}木"]}, {"{1}": "⿰日月", "{2}": "⿰{3}月", "{3}": "{2}"}
    )
    assert [to_ids(t) for t in source.local_parses("X")] == ["⿱⿰日月木"]
    assert list(source.local_parses("Y")) == []  # phi_cycle


def test_selection_key_orders_by_depth_then_std_then_size_then_operators() -> None:
    shallow, deep = from_ids("⿰日月"), from_ids("⿰⿱日一月")
    std, nonstd = from_ids("⿰⿱日一月"), from_ids("⿰⿸日一月")
    small, large = from_ids("⿰⿱日一月"), from_ids("⿲⿱日一月木")
    assert selection_key(shallow) < selection_key(deep)
    assert selection_key(std) < selection_key(nonstd)
    assert selection_key(small) < selection_key(large)
    assert selection_key(from_ids("⿰⿱日一月"))[3] == "⿱⿰"  # pi(T) is the post-order operators


def test_leaves_outside_the_component_vocabulary_are_resolved_through_their_own_tree() -> None:
    source = BabelStone(
        {"A": ["⿰B木"], "B": ["⿱日月"], "日": ["日"], "月": ["月"], "木": ["木"]}, {}
    )
    components, trees = canonicalise(source, num_components=3)
    assert "B" not in components
    assert to_ids(trees["A"]) == "⿰⿱日月木"


def test_cycles_unresolvable_leaves_and_depth_cap_route_to_s_unk() -> None:
    source = BabelStone({"A": ["⿰B木"], "B": ["⿱A月"], "木": ["木"], "月": ["月"]}, {})
    _, trees = canonicalise(source, num_components=2)
    assert "A" not in trees and "B" not in trees
    chain = {"A": ["⿰B木"], "B": ["⿰C木"], "C": ["⿰日木"], "日": ["日"], "木": ["木"]}
    assert "A" not in canonicalise(BabelStone(chain, {}), num_components=2, max_depth=2)[1]


def test_real_entries(babelstone: BabelStone) -> None:
    _, trees = canonicalise(babelstone, num_components=5000)
    assert to_ids(trees["杲"]) != to_ids(trees["杳"])
    assert "在" not in trees  # its only IDS uses {57}, which BabelStone marks unrepresentable
    assert all(depth(t) <= 6 for t in trees.values())
    assert {o for t in trees.values() for o in postorder_operators(t)} <= set(OPERATORS)


def test_table_round_trip(babelstone: BabelStone, tmp_path: Path) -> None:
    components, trees = canonicalise(babelstone, num_components=120)
    save_table(tmp_path / "t.tsv", components, trees)
    assert load_table(tmp_path / "t.tsv") == (components, trees)


def test_canonicalisation_is_identical_across_hash_seeds(tmp_path: Path) -> None:
    script = (
        "import sys; from cnm_bert.ids import *; "
        f"source = BabelStone.read({str(DATA / 'ids_excerpt.txt')!r}); "
        "save_table(sys.argv[1], *canonicalise(source, 120))"
    )
    outputs = []
    for seed in ("1", "2"):
        out = tmp_path / f"{seed}.tsv"
        env = {**os.environ, "PYTHONHASHSEED": seed}
        subprocess.run([sys.executable, "-c", script, str(out)], check=True, env=env)
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


def test_rejected_is_an_exception() -> None:
    with pytest.raises(Rejected):
        from_ids("⿰木")
