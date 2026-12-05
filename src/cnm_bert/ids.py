"""IDS parsing and the deterministic canonicalisation of Appendix B.

A tree is either a leaf, the component codepoint itself (a one-character string), or a pair
``(operator, children)``. Trees serialise to prefix IDS strings, which are unambiguous because
every operator has a fixed arity and every leaf is one codepoint.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

Tree = str | tuple[str, tuple["Tree", ...]]

OPERATORS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"  # the 12 standard IDCs of phi_ops
TERNARY = "⿲⿳"
STD_OPERATORS = "⿰⿱"  # the high-frequency subset of the std(T) predicate in Eq. 7
PUA_RANGES = ((0xE000, 0xF8FF), (0xF0000, 0xFFFFD), (0x100000, 0x10FFFD))
_TOKEN = re.compile(r"\{\d+\}|.")


class Rejected(Exception):
    """A candidate parse failed one of the predicates of Appendix B."""


def arity(operator: str) -> int:
    return 3 if operator in TERNARY else 2


def is_pua(char: str) -> bool:
    return any(lo <= ord(char) <= hi for lo, hi in PUA_RANGES)


def depth(tree: Tree) -> int:
    return 0 if isinstance(tree, str) else 1 + max(depth(c) for c in tree[1])


def size(tree: Tree) -> int:
    return 1 if isinstance(tree, str) else 1 + sum(size(c) for c in tree[1])


def leaves(tree: Tree) -> list[str]:
    return [tree] if isinstance(tree, str) else [x for c in tree[1] for x in leaves(c)]


def postorder_operators(tree: Tree) -> str:
    return "" if isinstance(tree, str) else "".join(map(postorder_operators, tree[1])) + tree[0]


def to_ids(tree: Tree) -> str:
    return tree if isinstance(tree, str) else tree[0] + "".join(map(to_ids, tree[1]))


def from_ids(ids: str) -> Tree:
    tokens = _TOKEN.findall(ids)
    tree, end = _parse(tokens, 0, {}, frozenset())
    if end != len(tokens):
        raise Rejected(f"trailing input in {ids!r}")
    return tree


def selection_key(tree: Tree) -> tuple[int, bool, int, str]:
    """Eq. 7: (d(T), not std(T), |T|, pi(T)), compared lexicographically, smaller first."""
    ops = postorder_operators(tree)
    return depth(tree), not all(o in STD_OPERATORS for o in ops), size(tree), ops


def _parse(
    tokens: list[str], i: int, aliases: dict[str, str], seen: frozenset[str]
) -> tuple[Tree, int]:
    """Parse one prefix expression, substituting numbered aliases ``{n}`` as it goes."""
    if i >= len(tokens):
        raise Rejected("truncated sequence")
    token = tokens[i]
    if token in OPERATORS:
        children, i = [], i + 1
        for _ in range(arity(token)):
            child, i = _parse(tokens, i, aliases, seen)
            children.append(child)
        return (token, tuple(children)), i
    if token.startswith("{"):  # phi_cycle and phi_leaves: aliases must resolve to codepoints
        if token in seen:
            raise Rejected("alias cycle")
        fragment = aliases.get(token, "")
        if not fragment or "？" in fragment:
            raise Rejected("unresolvable alias")
        inner = _TOKEN.findall(fragment)
        subtree, end = _parse(inner, 0, aliases, seen | {token})
        if end != len(inner):
            raise Rejected("malformed alias")
        return subtree, i + 1
    if token == "？":
        raise Rejected("unrepresentable component")
    if is_pua(token):
        raise Rejected("private-use codepoint")  # phi_pua
    if 0x2FF0 <= ord(token) <= 0x2FFF or token in "〾㇯":
        raise Rejected("non-standard operator or marker")  # phi_ops
    return token, i + 1


@dataclass(frozen=True)
class BabelStone:
    """The candidate IDS strings of every character, and the table of numbered aliases."""

    candidates: dict[str, list[str]]
    aliases: dict[str, str]

    @classmethod
    def read(cls, path: str | Path) -> BabelStone:
        return cls.parse(Path(path).read_text(encoding="utf-8-sig").splitlines())

    @classmethod
    def parse(cls, lines: Iterable[str]) -> BabelStone:
        candidates: dict[str, list[str]] = {}
        aliases: dict[str, str] = {}
        for line in lines:
            fields = line.rstrip("\r\n").split("\t")
            if line.startswith("#") and len(fields) >= 3 and re.fullmatch(r"\{\d+\}", fields[1]):
                aliases[fields[1]] = fields[3].strip() if len(fields) > 3 else ""
            elif line.startswith("U+") and len(fields) >= 3:
                candidates[fields[1]] = [f[1 : f.index("$")] for f in fields[2:] if f[:1] == "^"]
        return cls(candidates, aliases)

    def local_parses(self, char: str) -> Iterator[Tree]:
        """Candidates of one character that pass phi_pua, phi_ops, phi_cycle and phi_leaves."""
        for ids in self.candidates.get(char, []):
            tokens = _TOKEN.findall(ids)
            try:
                tree, end = _parse(tokens, 0, self.aliases, frozenset())
            except Rejected:
                continue
            if end == len(tokens):
                yield tree


def canonicalise(
    source: BabelStone, num_components: int = 5000, max_depth: int = 6
) -> tuple[list[str], dict[str, Tree]]:
    """Map every character to exactly one tree, or leave it out when no candidate survives.

    ``V_cmp`` is the ``num_components`` codepoints that occur in the most characters' parses
    (ties by codepoint). A leaf outside ``V_cmp`` is resolved through its own canonical tree
    until every leaf lies in ``V_cmp``; a candidate whose resolution re-enters a character in
    progress, reaches an unresolvable leaf or exceeds ``max_depth`` is discarded. Among the
    survivors the smallest Eq. 7 key wins, and an exact tie keeps the first listed in the file.
    """
    chars = sorted(source.candidates)
    local = {c: list(source.local_parses(c)) for c in chars}
    counts = Counter(x for c in chars for x in {leaf for t in local[c] for leaf in leaves(t)})
    components = sorted(counts, key=lambda x: (-counts[x], x))[:num_components]
    vocabulary = set(components)
    memo: dict[str, Tree | None] = {}
    in_progress: set[str] = set()

    def resolve(tree: Tree) -> Tree:
        if isinstance(tree, str):
            if tree in vocabulary:
                return tree
            if tree in in_progress:
                raise Rejected("cycle")
            resolved = canonical(tree)
            if resolved is None:
                raise Rejected("leaf outside V_cmp")
            return resolved
        return tree[0], tuple(resolve(c) for c in tree[1])

    def canonical(char: str) -> Tree | None:
        if char not in memo:
            in_progress.add(char)
            survivors = []
            for tree in local.get(char, []):
                try:
                    resolved = resolve(tree)
                except Rejected:
                    continue
                if depth(resolved) <= max_depth:
                    survivors.append(resolved)
            in_progress.discard(char)
            memo[char] = min(survivors, key=selection_key) if survivors else None
        return memo[char]

    trees = {c: t for c in chars if (t := canonical(c)) is not None}
    return components, trees


def save_table(path: str | Path, components: list[str], trees: dict[str, Tree]) -> None:
    """One line of components, then one ``char<TAB>ids`` line per character in codepoint order."""
    rows = [f"{c}\t{to_ids(trees[c])}" for c in sorted(trees)]
    Path(path).write_text("\n".join(["".join(components), *rows]) + "\n", encoding="utf-8")


def load_table(path: str | Path) -> tuple[list[str], dict[str, Tree]]:
    first, *rows = Path(path).read_text(encoding="utf-8").splitlines()
    return list(first), {r[0]: from_ids(r[2:]) for r in rows}
