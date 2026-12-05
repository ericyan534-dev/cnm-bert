"""Build the structure table: download the pinned BabelStone IDS file and canonicalise it.

python scripts/build_structure.py --output data/structure.tsv
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import urllib.request
from collections import Counter
from pathlib import Path

from cnm_bert.ids import BabelStone, canonicalise, depth, save_table

IDS_URL = "https://babelstone.co.uk/CJK/IDS.TXT"
IDS_SHA256 = (
    "cc2a0a97e6a51ed6ebe59870ef2af66e83f3c3c27387d79b4441bb2d791d78b1"  # 2025-06-27, 97,680
)
log = logging.getLogger("build_structure")


def fetch(path: Path, url: str = IDS_URL, sha256: str = IDS_SHA256) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "cnm-bert"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{path} has sha256 {digest}, expected {sha256} (BabelStone 2025-06-27)")
    return path


def main(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids-file", type=Path, default=Path("data/IDS.TXT"))
    parser.add_argument("--sha256", default=IDS_SHA256)
    parser.add_argument("--output", type=Path, default=Path("data/structure.tsv"))
    parser.add_argument("--num-components", type=int, default=5000)
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args(argv)
    source = BabelStone.read(fetch(args.ids_file, sha256=args.sha256))
    components, trees = canonicalise(source, args.num_components, args.max_depth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_table(args.output, components, trees)
    stats = {
        "characters": len(source.candidates),
        "with_tree": len(trees),
        "to_s_unk": len(source.candidates) - len(trees),
        "components": len(components),
        **{f"depth_{d}": n for d, n in sorted(Counter(map(depth, trees.values())).items())},
    }
    log.info("%s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
