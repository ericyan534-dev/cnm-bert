"""Configuration of CNM-BERT: a BERT configuration plus the structural pathway (Table 6)."""

from __future__ import annotations

from typing import Any

from transformers import BertConfig


class CNMBertConfig(BertConfig):
    model_type = "cnm-bert"

    def __init__(
        self,
        struct_dim: int = 256,
        num_components: int = 5000,
        num_operators: int = 16,
        max_tree_depth: int = 6,
        num_characters: int = 0,
        num_tree_nodes: int = 0,
        structure_encoder: str = "tree",
        fuse_structure: bool = True,
        fusion_layernorm: bool = True,
        aux_loss_weight: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """``num_characters`` and ``num_tree_nodes`` size the tree buffers of a built table.

        ``structure_encoder`` is ``"tree"`` (Eqs. 1-4) or ``"flat"``, the bag-of-components mean
        of ablation row 5; ``fuse_structure=False`` is ablation row 4, where the structural
        embedding feeds only the auxiliary loss. ``fusion_layernorm=False`` drops Eq. 5's
        LayerNorm, the variant under which Identity+Zero reproduces BERT exactly at step 0.
        """
        if structure_encoder not in ("tree", "flat"):
            raise ValueError(
                f"structure_encoder must be 'tree' or 'flat', not {structure_encoder!r}"
            )
        super().__init__(**kwargs)
        self.struct_dim = struct_dim
        self.num_components = num_components
        self.num_operators = num_operators
        self.max_tree_depth = max_tree_depth
        self.num_characters = num_characters
        self.num_tree_nodes = num_tree_nodes
        self.structure_encoder = structure_encoder
        self.fuse_structure = fuse_structure
        self.fusion_layernorm = fusion_layernorm
        self.aux_loss_weight = aux_loss_weight
