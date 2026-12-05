# CNM-BERT

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <img src=".github/assets/banner-light.svg" alt="CNM-BERT: A Drop-In Structural Embedding for Chinese Characters via Ideographic Description Sequences" width="1200" height="200">
</picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-B22D22?style=flat-square&labelColor=17181A" alt="License" height="20"></a>
  <a href="https://github.com/ericyan534-dev/cnm-bert/commits/main"><img src="https://img.shields.io/github/last-commit/ericyan534-dev/cnm-bert?style=flat-square&labelColor=17181A&color=B22D22" alt="Last commit" height="20"></a>
  <img src="https://img.shields.io/github/languages/top/ericyan534-dev/cnm-bert?style=flat-square&labelColor=17181A&color=B22D22" alt="Top language" height="20">
  <a href="https://github.com/ericyan534-dev/cnm-bert/stargazers"><img src="https://img.shields.io/github/stars/ericyan534-dev/cnm-bert?style=flat-square&labelColor=17181A&color=B22D22" alt="Stars" height="20"></a>
  <a href="https://liqianyan.com/cnm-bert/"><img src="https://img.shields.io/badge/paper-liqianyan.com-B22D22?style=flat-square&labelColor=17181A" alt="Paper" height="20"></a>
</p>

CNM-BERT gives BERT the shape of every Chinese character it reads: each character's Ideographic Description Sequence becomes a tree, a small recursive network turns the tree into a vector, and that vector is fused into the token embedding, so a character that BERT's vocabulary maps to `[UNK]` still arrives with its components and their layout. This repository is the code for the paper [CNM-BERT: A Drop-In Structural Embedding for Chinese Characters via Ideographic Description Sequences](https://liqianyan.com/cnm-bert/) by Liqian Yan and Thomas Sing-wing Wu.

<p align="center">
  <img src=".github/assets/tree.svg" alt="The canonical IDS tree of 繭: ⿱ over 艹 and ⿵, which encloses 冂 around ⿲ of 糹, 丨 and 虫" width="420">
</p>

The tree above is the one the model reads for 繭 (cocoon), drawn from the structure table by `python scripts/draw_tree.py 繭`. Leaves are components, each embedded and normalised; every operator node combines its children with an operator-conditioned layer and a residual mean (Eqs. 1 to 4 of the paper). The encoder runs once per distinct character in a batch, and the Transformer above it is BERT's, unchanged.

## Install

```bash
git clone https://github.com/ericyan534-dev/cnm-bert.git && cd cnm-bert
pip install -e .
python scripts/build_structure.py   # downloads BabelStone IDS.TXT (2025-06-27, sha256 checked) and writes data/structure.tsv
```

The structure table is deterministic: the same IDS file gives the same bytes on every run and every hash seed. Of the 97,680 ideographs in the file, 96,604 receive a canonical tree over a vocabulary of 5,000 components, and the remaining 1,076 use the learned `s_unk` embedding.

## Use it

```python
from cnm_bert import CNMBertModel
from cnm_bert.build import from_bert

model, tokenizer = from_bert(CNMBertModel, "bert-base-chinese", "data/structure.tsv")
batch = tokenizer(["蠶吐絲作繭", "瀓"], padding=True, return_tensors="pt")
print(model(**batch).last_hidden_state.shape)  # torch.Size([2, 7, 768])
```

The tokenizer is BERT's, with one extra output, `struct_ids`, read from the raw string: 瀓 is `[UNK]` to `bert-base-chinese` and still gets its own tree. A trained checkpoint saves and loads through `AutoModel`, `AutoModelForMaskedLM`, the four task heads and `AutoTokenizer` once `cnm_bert` is imported.

## Run the experiments

Each experiment is one command and one config. Every config has a smoke counterpart that runs in minutes on a laptop.

| Paper | Command |
|---|---|
| Pre-training corpus (§4.2) | `python scripts/prepare_corpus.py --config configs/corpus.yaml` |
| Pre-training, base and large (§3.5, §4.4) | `torchrun --nproc_per_node 8 scripts/pretrain.py --config configs/pretrain/base.yaml` (or `large.yaml`) |
| Ablations, Table 4 | the same command with `baseline-wwm.yaml`, `structure-only.yaml`, `loss-only.yaml` or `flat-fusion.yaml` |
| Controlled BERT re-training (§4.1) | the same command with `baseline-bert.yaml` |
| CLUE, MRC and NER, Tables 2 and 3 | `python scripts/finetune.py --config configs/finetune/clue.yaml --model outputs/pretrain/base/final` |
| CCD structural probing, Table 1 | `python scripts/probe_ccd.py --config configs/probe/ccd.yaml --model outputs/pretrain/base/final` |
| Parameters and throughput (§5.5) | `python scripts/benchmark.py --bert bert-base-chinese` |

`configs/pretrain/base.yaml` holds the whole recipe: LAMB at a peak learning rate of 1e-4 with 10,000 warm-up steps, 1,000,000 steps at an effective batch of 256 (512 for large), FP16, weight decay 0.01 and λ = 0.1 for the auxiliary loss. The fine-tuning script runs every task over the learning rates {1, 2, 3, 5}e-5 and seeds 42 to 46 with early stopping on dev, then writes dev means, test scores where labels are public, and CLUE submission files to `outputs/finetune`. It takes any encoder on the Hub as `--model`, so released baselines go through the same protocol. The probe expects CCD as JSON lines in the format described at the top of `scripts/probe_ccd.py`; NER expects character-per-line BIO files for MSRA, OntoNotes 4.0 and Weibo under `data/ner`.

The structural pathway of the base model adds these parameters, as printed by `scripts/benchmark.py`:

| Part | Parameters |
|---|---|
| Component table, 5,000 × 256 | 1,280,000 |
| Operator table, 16 × 256 | 4,096 |
| Binary and ternary Tree-MLP layers | 459,264 |
| Fusion projection, 768 × 1,024 + 768 | 787,200 |
| `s_null` and `s_unk` | 512 |
| LayerNorms | 2,560 |
| **Total** | **2,533,632** |

## Repository

`src/cnm_bert` is the library: IDS canonicalisation (`ids.py`), the model and its Hugging Face heads, the tokenizer, whole-word masking and LAMB. `scripts` holds one file per experiment, `configs` their settings, and `tests` checks every equation against a direct implementation, plus each command end to end on small synthetic inputs. `docs/ALIGNMENT.md` maps every statement of the paper's method to the line that implements it and the test that pins it.

```bash
pip install -e ".[dev]" && pytest && ruff check . && mypy
```

## Citation

```bibtex
@misc{yan2026cnmbert,
  title  = {{CNM-BERT}: A Drop-In Structural Embedding for Chinese Characters
            via Ideographic Description Sequences},
  author = {Yan, Liqian and Wu, Thomas Sing-wing},
  year   = {2026},
  note   = {Under review at ACL Rolling Review},
  url    = {https://liqianyan.com/cnm-bert/}
}
```

## Licence

Apache 2.0. The IDS data comes from Andrew West's [BabelStone IDS database](https://babelstone.co.uk/CJK/IDS.TXT), and the evaluation datasets belong to their authors.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <img src=".github/assets/divider-light.svg" alt="Decorative wave divider" width="1200" height="40">
</picture>
</p>
