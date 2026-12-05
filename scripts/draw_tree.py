"""Draw a character's canonical IDS tree from the structure table as an SVG.

python scripts/draw_tree.py 龘 --structure data/structure.tsv --output .github/assets/tree.svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cnm_bert.ids import Tree, depth, load_table, to_ids

STYLE = (
    "text{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;"
    "text-anchor:middle;dominant-baseline:central;fill:#17181a}"
    "line{stroke:#8a8d91;stroke-width:1.5}circle{fill:#fff;stroke:#b22d22;stroke-width:2}"
    ".leaf{fill:#f6f1ee;stroke:#17181a}.caption{font-size:15px;fill:#5b5e63}"
    "@media (prefers-color-scheme:dark){text{fill:#eceae6}circle{fill:#17181a}"
    ".leaf{fill:#26282b;stroke:#eceae6}.caption{fill:#a9abae}}"
)


def layout(
    tree: Tree, level: int, cursor: list[float], out: list[tuple[float, int, str, list[int]]]
) -> int:
    """Place leaves left to right and each operator above the mean of its children."""
    if isinstance(tree, str):
        out.append((cursor[0], level, tree, []))
        cursor[0] += 1
        return len(out) - 1
    kids = [layout(child, level + 1, cursor, out) for child in tree[1]]
    out.append((sum(out[k][0] for k in kids) / len(kids), level, tree[0], kids))
    return len(out) - 1


def svg(char: str, tree: Tree) -> str:
    nodes: list[tuple[float, int, str, list[int]]] = []
    layout(tree, 1, [0.0], nodes)
    width, height = 96 * max(n[0] for n in nodes) + 160, 110 * (depth(tree) + 1) + 140

    def at(i: int) -> tuple[float, float]:
        return 80 + 96 * nodes[i][0], 40 + 110 * nodes[i][1]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height}" '
        f'viewBox="0 0 {width:.0f} {height}">',
        f"<style>{STYLE}</style>",
    ]
    root = len(nodes) - 1
    parts.append(f'<text x="{at(root)[0]:.0f}" y="40" font-size="44">{char}</text>')
    parts.append(
        f'<line x1="{at(root)[0]:.0f}" y1="70" x2="{at(root)[0]:.0f}" y2="{at(root)[1] - 26:.0f}"/>'
    )
    for i, (_, _, _, kids) in enumerate(nodes):
        for k in kids:
            (x1, y1), (x2, y2) = at(i), at(k)
            parts.append(
                f'<line x1="{x1:.0f}" y1="{y1 + 26:.0f}" x2="{x2:.0f}" y2="{y2 - 26:.0f}"/>'
            )
    for i, (_, _, label, kids) in enumerate(nodes):
        x, y = at(i)
        kind = "" if kids else ' class="leaf"'
        parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="26"{kind}/>')
        parts.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="28">{label}</text>')
    parts.append(
        f'<text class="caption" x="{width / 2:.0f}" y="{height - 30}">'
        f"{char} = {to_ids(tree)}</text>"
    )
    return "\n".join([*parts, "</svg>"]) + "\n"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("char")
    parser.add_argument("--structure", default="data/structure.tsv")
    parser.add_argument("--output", type=Path, default=Path(".github/assets/tree.svg"))
    args = parser.parse_args(argv)
    _, trees = load_table(args.structure)
    output: Path = args.output
    output.write_text(svg(args.char, trees[args.char]), encoding="utf-8")
    return output


if __name__ == "__main__":
    main()
