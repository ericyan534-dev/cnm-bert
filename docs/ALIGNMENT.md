# Paper to code

Every equation, architectural statement, hyper-parameter and training detail in the method, setup and appendices of the paper, with the line that implements it and the test that pins it. Paths are relative to `src/cnm_bert/` unless they start with `scripts/`, `configs/` or `tests/`; tests are named `file::function`.

Where the paper gives two values for one quantity, the method section's equation governs. Those choices are marked **choice** and take one line each.

## Inputs and tokenisation (§3.1)

| Paper | Code | Test |
|---|---|---|
| One Han character per position, BERT vocabulary unchanged (21,128) | `tokenization_cnm_bert.py:20` subclasses BERT's tokenizer and loads its vocabulary as is | `test_model.py::test_struct_ids_come_from_the_raw_string` |
| Inputs are `input_ids`, `attention_mask`, `token_type_ids` and `struct_idx ∈ ℕ^{B×T}` | `tokenization_cnm_bert.py:25` adds `struct_ids` to the model inputs; `modeling_cnm_bert.py:193` takes it | `test_model.py::test_task_heads_accept_tokenizer_output` |
| `struct_idx` is computed from the raw Unicode string, valid where `input_ids` is `[UNK]` | `tokenization_cnm_bert.py:74` reads the character under each token's offsets in the input text | `test_model.py::test_struct_ids_come_from_the_raw_string`, `::test_different_oov_characters_get_different_inputs` |
| Non-Han positions use `s_∅`; Han characters missing from the table use `s_unk` | `tokenization_cnm_bert.py:39-44`; ids 0 and 1, `modeling_cnm_bert.py:29`, `:91` | `test_model.py::test_struct_ids_come_from_the_raw_string` |

## Structural representation and canonicalisation (§3.2, §4.2, Appendix B)

| Paper | Code | Test |
|---|---|---|
| IDS from BabelStone, 97,680 CJK Unified Ideographs | `scripts/build_structure.py:17-20` pins the 2025-06-27 file by SHA-256 | `test_experiments.py::test_build_structure_checks_the_pinned_file` |
| φ_pua: no codepoint in U+E000–F8FF, U+F0000–FFFFD, U+100000–10FFFD | `ids.py:21`, `:97-98` | `test_ids.py::test_filters_reject` |
| φ_ops: internal nodes are the 12 IDCs ⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻; other operators and markers (〾, ⿼⿽⿾⿿, ㇯) discard the candidate | `ids.py:18`, `:99-100` | `test_ids.py::test_filters_reject`, `::test_real_entries` |
| φ_cycle: alias resolution terminates without a cycle | `ids.py:85-86` (numbered aliases), `:162-163` (component resolution) | `test_ids.py::test_alias_resolution_and_alias_cycle`, `::test_cycles_unresolvable_leaves_and_depth_cap_route_to_s_unk` |
| φ_leaves: every leaf is a codepoint or resolves to one; aliases are resolved until all leaves lie in V_cmp | `ids.py:84-96`, `:159-170` | `test_ids.py::test_alias_resolution_and_alias_cycle`, `::test_leaves_outside_the_component_vocabulary_are_resolved_through_their_own_tree` |
| Selection by lexicographic (d(T), ¬std(T), \|T\|, π(T)), Eq. 7, with π the post-order operator sequence | `ids.py:65-68`, `:182` | `test_ids.py::test_selection_key_orders_by_depth_then_std_then_size_then_operators` |
| Canonicalisation is deterministic, one tree per character | `ids.py:150` iterates in codepoint order; `:153` breaks frequency ties by codepoint; an exact key tie keeps the first candidate in the file | `test_ids.py::test_canonicalisation_is_identical_across_hash_seeds` |
| Maximum tree depth 6 | `ids.py:179`; `configs/pretrain/base.yaml:9` | `test_ids.py::test_real_entries`, `::test_cycles_unresolvable_leaves_and_depth_cap_route_to_s_unk` |
| Component vocabulary of about 5,000 | `ids.py:153` keeps the 5,000 most widely shared components (`scripts/build_structure.py --num-components`, default 5000) | `test_ids.py::test_leaves_outside_the_component_vocabulary_are_resolved_through_their_own_tree` |
| A character with no surviving candidate maps to `s_unk` | `ids.py:182`, `:185`; `tokenization_cnm_bert.py:43-44` | `test_ids.py::test_real_entries` (在, whose only IDS uses an unrepresentable alias) |
| OOV characters keep a tree built from shared components (component recovery) | the table covers all 97,680 ideographs, not only BERT's vocabulary; `tokenization_cnm_bert.py:74` | `test_model.py::test_different_oov_characters_get_different_inputs` |

- **Choice, operator vocabulary.** §4.2 and φ_ops name 12 operators; §4.4, Table 6 and Appendix C name 16 rows. Canonical trees use only the 12 (ids 0–11), and the operator table has the 16 rows Appendix C counts (16 × 256 = 4,096), rows 12–15 being the reserved special slots, `[UNK_OP]` among them.
- **Choice, Figure 1.** Eq. 7 prefers the shallowest surviving candidate, so 辯 canonicalises to ⿲辛言辛 (depth 1) when 辛 and 言 are in V_cmp; Figure 1 draws the depth-2 expansion. Eq. 7 governs.
- **Measured, not chosen.** The paper says about 3% of characters fall back to `s_unk`; the pinned file gives 1,076 of 97,680 (1.1%).

## Tree-MLP (§3.3, Appendix C)

| Paper | Code | Test |
|---|---|---|
| E_cmp ∈ ℝ^{\|V_cmp\|×d_s}, E_op ∈ ℝ^{\|V_op\|×d_s} | `modeling_cnm_bert.py:86-87` | `test_model.py::test_parameter_counts_follow_appendix_c` |
| Eq. 1, h_n = LayerNorm(E_cmp(c)) at leaves | `modeling_cnm_bert.py:123` | `test_structure_encoder.py::test_batched_encoder_equals_the_recursion_for_every_character` |
| Eq. 2, h_cat = [E_op(o); h_c1; …; h_ck], k ∈ {2, 3} | `modeling_cnm_bert.py:134-135` | same |
| Eq. 3, h_n = LayerNorm(GELU(W_k h_cat + b_k) + (1/k) Σ h_ci), W_2 ∈ ℝ^{d_s×3d_s}, W_3 ∈ ℝ^{d_s×4d_s} | `modeling_cnm_bert.py:89`, `:136-137` | same, and `test_model.py::test_parameter_counts_follow_appendix_c` |
| Eq. 4, s_x = h_root, computed bottom-up | `modeling_cnm_bert.py:130` visits heights 1 to 6 in ascending order; `:139` reads the root | `test_structure_encoder.py::test_batched_encoder_equals_the_recursion_for_every_character`, `::test_every_leaf_of_a_deep_tree_receives_gradient` |
| Eq. 10, the encoder is a fold; a shared subtree has one identical state | `modeling_cnm_bert.py:118-139` computes the same function of the same subtree wherever it occurs | `test_structure_encoder.py::test_batched_encoder_equals_the_recursion_for_every_character` |
| Trees precompiled into a topologically sorted post-order instruction buffer | `modeling_cnm_bert.py:32-69`, held as model buffers at `:93-97` | `test_model.py::test_save_and_reload_through_the_auto_classes` |
| Structure computed once per unique character in the batch and gathered back through `struct_idx` | `modeling_cnm_bert.py:141-147` | `test_structure_encoder.py::test_forward_runs_the_tree_once_per_unique_character` |
| d_s = 256 | `configs/pretrain/base.yaml:7` | `test_experiments.py::test_configs_carry_table_6` |
| Parameters: binary 196,864, ternary 262,400, operator table 4,096, special embeddings 512, fusion ≈0.79M, component table ≈1.28M | `scripts/benchmark.py:23-44` prints them for a built model | `test_experiments.py::test_benchmark_counts_parameters_and_times_both_models` |

- **Choice, Tree-MLP width.** §4.4 and Table 6 give a hidden size of 512 for f_k; Eq. 3 is a single projection W_k ∈ ℝ^{d_s×(k+1)d_s}, and Appendix C counts exactly that. Eq. 3 governs, and no 512-wide layer exists.
- **Choice, LayerNorm sharing.** Eq. 3 writes one LayerNorm for internal nodes of both arities; the code shares it (`modeling_cnm_bert.py:90`).

## Fusion (§3.4, §4.4)

| Paper | Code | Test |
|---|---|---|
| Eq. 5, z = LayerNorm(W_f [e_tok; s_x] + b_f), W_f ∈ ℝ^{d×(d+d_s)} | `modeling_cnm_bert.py:150-159`, applied at `:202-205` to the token embedding alone | `test_model.py::test_embedding_interface_follows_eqs_5_and_6` |
| Eq. 6, e = z + p + g, then BERT's embedding LayerNorm and dropout | `modeling_cnm_bert.py:205` passes z to BERT's own embedding module as `inputs_embeds` | `test_model.py::test_embedding_interface_follows_eqs_5_and_6` |
| Transformer layers unchanged | `modeling_cnm_bert.py:181` subclasses `BertModel`; heads at `:213-271` are BERT's | `test_model.py::test_task_heads_accept_tokenizer_output` |
| Fusion initialised Identity+Zero | `modeling_cnm_bert.py:174-178`, inside `_init_weights`, so it holds after `post_init` and `from_pretrained` | `test_model.py::test_identity_zero_fusion_survives_construction_and_loading`, `::test_structure_has_no_effect_at_initialisation` |
| Learnable `s_∅` and `s_unk` | `modeling_cnm_bert.py:91`, `:171` | `test_structure_encoder.py::test_forward_runs_the_tree_once_per_unique_character` |
| The structural pathway always applies | `modeling_cnm_bert.py:198-199` raises when `struct_ids` is missing | `test_model.py::test_missing_struct_ids_is_an_error` |

- **Choice, Eq. 5.** Eq. 5 is implemented with its LayerNorm; `fusion_layernorm: false` (`configuration_cnm_bert.py`) runs the variant without it. See the last section.

## Pre-training objective (§3.5, Appendix D)

| Paper | Code | Test |
|---|---|---|
| Whole-word masking over Jieba words, 15% budget | `data.py:18-27` (Jieba word of each token), `:51-62` | `test_pretraining.py::test_whole_words_are_masked_within_a_15_percent_budget` |
| 80/10/10 replacement | `data.py:73-78` | `test_pretraining.py::test_80_10_10_and_aligned_structural_corruption` |
| The structural index follows the corrupted token (Appendix D, aligned structural corruption) | `data.py:79-80`: `[MASK]` gets `s_∅`, a random token its own structure, a kept token keeps its own | same |
| Eq. 13, MLM loss over masked positions given the corrupted tokens and structure | `modeling_cnm_bert.py:238-239`, BERT's MLM head and loss | `test_pretraining.py::test_auxiliary_loss_is_eq_14` (total minus MLM) |
| Eq. 14, aux loss −(1/L_m) Σ_l log σ(g(s_tgt))[c_l] with s_tgt = Enc(T_x) from the gold tree and g: ℝ^{d_s} → ℝ^{\|V_cmp\|} | `modeling_cnm_bert.py:218`, `:221-236` | `test_pretraining.py::test_auxiliary_loss_is_eq_14` |
| s_tgt reaches only the auxiliary head | `modeling_cnm_bert.py:231` encodes the gold tree for the head; the Transformer sees the corrupted `struct_ids` | `test_pretraining.py::test_80_10_10_and_aligned_structural_corruption` |
| Gold leaf components as targets, through the pre-training path | `data.py:72` (`struct_labels`), `modeling_cnm_bert.py:232` reads the leaves from the tree buffers | `test_pretraining.py::test_auxiliary_targets_reach_the_loss_through_the_pretraining_path` |
| Eq. 15, L = L_MLM + λ L_aux, λ = 0.1 | `modeling_cnm_bert.py:245-246`; `configs/pretrain/base.yaml:12` | `test_pretraining.py::test_auxiliary_loss_is_eq_14` |

- **Choice, reduction.** Eqs. 13 and 14 are written as sums over masked positions; both losses are averaged over masked positions, as BERT's MLM loss is, so λ keeps its meaning at any batch size.

## Setup and hyper-parameters (§4, Table 6)

| Paper | Code | Test |
|---|---|---|
| Base: 12 layers, hidden 768, 12 heads, intermediate 3,072, from `bert-base-chinese` | `configs/pretrain/base.yaml:4`; the backbone shape is read from the checkpoint by `build.py:28-42` | `test_experiments.py::test_configs_carry_table_6` |
| Large: 24 layers, hidden 1,024, 16 heads, intermediate 4,096, from `hfl/chinese-roberta-wwm-ext-large` | `configs/pretrain/large.yaml:4` | same |
| BERT weights, the MLM head included, are kept | `build.py:42` loads the checkpoint into the CNM class | `test_model.py::test_structure_has_no_effect_at_initialisation` |
| LAMB | `optim.py:12-50`; `scripts/pretrain.py:59`, `:68` | `test_pretraining.py::test_lamb_step_matches_the_update_rule` |
| One peak learning rate, 1e-4, for every parameter | `configs/pretrain/base.yaml:24`; the only optimiser groups are Trainer's decay and no-decay groups | `test_experiments.py::test_configs_carry_table_6` |
| 1,000,000 steps, 10,000 warm-up steps | `configs/pretrain/base.yaml:22-23` | same |
| Effective batch 256 (base), 512 (large) | `configs/pretrain/base.yaml:29`, `large.yaml:7`; `scripts/pretrain.py:26-39` derives gradient accumulation from it | `test_experiments.py::test_effective_batch_size_sets_gradient_accumulation` |
| FP16, gradient clipping | `configs/pretrain/base.yaml:27`, `:30` | `test_experiments.py::test_configs_carry_table_6` |
| Weight decay 0.01, max sequence length 512, MLM rate 0.15 | `configs/pretrain/base.yaml:16-17`, `:26` | same |
| The config is what the run uses | `scripts/pretrain.py:42-76` reads every value from it | `test_experiments.py::test_pretrain_reads_its_config_and_saves_a_loadable_checkpoint` |
| Corpus: Chinese Wikipedia plus filtered CommonCrawl, ≈4B tokens, HTML, deduplication and non-Chinese filtering | `scripts/prepare_corpus.py:36-47`; `configs/corpus.yaml` | `test_experiments.py::test_prepare_corpus_filters_and_deduplicates` |
| Controlled re-training of BERT under the same recipe, without WWM (§4.1) | `configs/pretrain/baseline-bert.yaml` | `test_experiments.py::test_configs_carry_table_6` |

- **Choice, corpus sources.** The paper names Wikipedia and filtered CommonCrawl; `configs/corpus.yaml` uses the `20231101.zh` Wikipedia dump and the Chinese part of mC4 (`allenai/c4`), the public filtered CommonCrawl release, with a 4B-token budget.
- **Choice, decay.** The paper gives warm-up but no decay shape; the schedule decays linearly to zero, as in BERT.

## Evaluation (§4.3, §5)

| Paper | Code | Test |
|---|---|---|
| CCD probing: `[CLS] x [SEP]`, four annotations, layout macro-F1, radical set F1, stroke-count MAE, stroke-type F1 | `scripts/probe_ccd.py:39-48`, `:51-66`, `:68-136` | `test_experiments.py::test_probe_reports_every_split_including_oov`, `::test_probe_metrics` |
| IID split; long-tail split training on high and mid tiers, testing on the lowest | `scripts/probe_ccd.py:172-180`; `configs/probe/ccd.yaml:5-7` | `test_experiments.py::test_probe_reports_every_split_including_oov` |
| OOV slice: long-tail test characters that the model's own tokenizer maps to `[UNK]` | `scripts/probe_ccd.py:47`, `:181` | same |
| Twelve tasks: TNEWS, IFLYTEK, AFQMC, CMNLI, CSL, CLUEWSC2020, CMRC 2018, DRCD, C3, MSRA, OntoNotes 4.0, Weibo; official and canonical splits | `scripts/finetune.py:47`, `:57-109`; `configs/finetune/clue.yaml:3` | `test_experiments.py::test_finetune_protocol_writes_results_and_submission`, `::test_configs_carry_table_6` |
| Learning-rate grid {1, 2, 3, 5}e-5, seeds 42–46, batch 32 (16 for IFLYTEK), warm-up ratio 0.1, 3–5 epochs (10 for WSC) | `configs/finetune/clue.yaml`; `scripts/finetune.py:337-351` | same |
| Early stopping and selection on the best dev metric | `scripts/finetune.py:356-357`, `:371`, `:386-389` | `test_experiments.py::test_finetune_protocol_writes_results_and_submission` |
| CLUE test accuracy (Table 2) | `scripts/finetune.py:390-394` writes `{task}_predict.json` for the CLUE leaderboard, and scores test splits whose labels are public | same |
| MRC EM/F1, C3 accuracy, NER span F1 | `scripts/finetune.py:207-246`, `:266-298` | `test_experiments.py::test_mrc_and_ner_metrics` |
| Baselines from released checkpoints under the same protocol | `scripts/finetune.py` and `scripts/probe_ccd.py` take any Hub encoder as `--model` | `test_experiments.py::test_finetune_protocol_writes_results_and_submission` |
| Ablation rows 1–5 of Table 4 | `configs/pretrain/{baseline-wwm,base,structure-only,loss-only,flat-fusion}.yaml`; `configuration_cnm_bert.py:21-22`; flat encoder at `modeling_cnm_bert.py:124-127`; no fusion at `:196-197` | `test_experiments.py::test_configs_carry_table_6`, `test_structure_encoder.py::test_flat_ablation_is_the_mean_of_leaf_states`, `::test_operator_and_order_separate_characters_that_flat_fusion_merges`, `test_model.py::test_loss_only_ablation_leaves_the_encoder_input_untouched` |
| §5.5 throughput at batch 32, length 512, against plain BERT | `scripts/benchmark.py:47-69` | `test_experiments.py::test_benchmark_counts_parameters_and_times_both_models` |

- **Choice, probe.** The paper does not say whether the encoder is frozen; the probe freezes it and trains linear heads on the hidden state at `x`, which tests what the representation already holds.
- **Choice, CCD tiers.** CCD's four frequency tiers (common, less common, terminology, rare) split as tiers 1–3 for training and tier 4 for the long-tail test.
- **Choice, flat fusion.** Appendix C describes "a mean over leaf component embeddings"; the flat encoder averages the leaf states of Eq. 1.

## Where the manuscript's statements cannot both hold

Eq. 5 puts a LayerNorm on the fused token embedding, while §4.4 says Identity+Zero initialisation preserves the pre-trained representation; with that LayerNorm the input to BERT changes at step 0.
Measured MLM loss on one masked batch: bert-base-chinese 1.0984, CNM-BERT without the Eq. 5 LayerNorm 1.0984, CNM-BERT as written 6.23 (`test_model.py::test_parity_variant_without_eq_5_layernorm_reproduces_bert`).
