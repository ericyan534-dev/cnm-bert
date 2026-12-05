"""CNM-BERT: the Tree-MLP structure encoder (Section 3.3) fused at BERT's embedding interface (3.4).

Structure ids: 0 is the null embedding s_null (non-Han positions), 1 is s_unk (Han characters
without a canonical tree) and ``k + 2`` is character ``k`` of the structure table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import (
    BertForMaskedLM,
    BertForMultipleChoice,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
    BertPreTrainedModel,
)
from transformers import initialization as init
from transformers.modeling_outputs import MaskedLMOutput

from .configuration_cnm_bert import CNMBertConfig
from .ids import OPERATORS, Tree, arity

NULL_ID, UNK_ID, FIRST_CHAR_ID = 0, 1, 2


def compile_trees(components: list[str], trees: dict[str, Tree]) -> dict[str, Tensor]:
    """Flatten every tree, in codepoint order, into a post-order instruction buffer.

    Per node: ``label`` (component id for a leaf, operator id otherwise), ``arity`` (0 for a
    leaf), ``height`` above the leaves, and ``children`` as offsets from the first node of the
    same character. ``offsets[k]`` is the first node of character ``k``; its root is the last.
    """
    component_id = {c: i for i, c in enumerate(components)}
    label: list[int] = []
    kind: list[int] = []
    height: list[int] = []
    children: list[list[int]] = []
    offsets = [0]

    def emit(tree: Tree, start: int) -> int:
        if isinstance(tree, str):
            label.append(component_id[tree])
            kind.append(0)
            height.append(0)
            children.append([-1, -1, -1])
        else:
            kids = [emit(child, start) for child in tree[1]]
            label.append(OPERATORS.index(tree[0]))
            kind.append(arity(tree[0]))
            height.append(1 + max(height[start + k] for k in kids))
            children.append(kids + [-1] * (3 - len(kids)))
        return len(label) - 1 - start

    for char in sorted(trees):
        emit(trees[char], offsets[-1])
        offsets.append(len(label))
    return {
        "node_label": torch.tensor(label, dtype=torch.int32),
        "node_arity": torch.tensor(kind, dtype=torch.int32),
        "node_height": torch.tensor(height, dtype=torch.int32),
        "node_children": torch.tensor(children, dtype=torch.int32).reshape(-1, 3),
        "char_offsets": torch.tensor(offsets, dtype=torch.int64),
    }


class StructureEncoder(nn.Module):
    """Computes s_x for the unique characters of a batch from trees held as buffers."""

    node_label: Tensor
    node_arity: Tensor
    node_height: Tensor
    node_children: Tensor
    char_offsets: Tensor

    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__()
        d = config.struct_dim
        self.flat = config.structure_encoder == "flat"
        self.max_depth = config.max_tree_depth
        self.component = nn.Embedding(config.num_components, d)  # E_cmp
        self.operator = nn.Embedding(config.num_operators, d)  # E_op
        self.leaf_norm = nn.LayerNorm(d, eps=config.layer_norm_eps)  # Eq. 1
        self.compose = nn.ModuleDict({"2": nn.Linear(3 * d, d), "3": nn.Linear(4 * d, d)})  # W_k
        self.node_norm = nn.LayerNorm(d, eps=config.layer_norm_eps)  # Eq. 3
        self.special = nn.Parameter(torch.zeros(2, d))  # s_null, s_unk
        n, m = config.num_tree_nodes, config.num_characters + 1
        self.register_buffer("node_label", torch.zeros(n, dtype=torch.int32))
        self.register_buffer("node_arity", torch.zeros(n, dtype=torch.int32))
        self.register_buffer("node_height", torch.zeros(n, dtype=torch.int32))
        self.register_buffer("node_children", torch.zeros(n, 3, dtype=torch.int32))
        self.register_buffer("char_offsets", torch.zeros(m, dtype=torch.int64))

    def load_table(self, components: list[str], trees: dict[str, Tree]) -> None:
        for name, value in compile_trees(components, trees).items():
            getattr(self, name).copy_(value)

    def _nodes(self, chars: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Global node ids of ``chars`` (contiguous per character), their owner and local base."""
        start, end = self.char_offsets[chars], self.char_offsets[chars + 1]
        lengths = end - start
        base = torch.cumsum(lengths, 0) - lengths
        owner = torch.repeat_interleave(torch.arange(len(chars), device=chars.device), lengths)
        local = torch.arange(int(lengths.sum()), device=chars.device)
        return start[owner] + local - base[owner], owner, base[owner]

    def leaf_components(self, chars: Tensor) -> tuple[Tensor, Tensor]:
        """For each leaf of each character: (index into ``chars``, component id)."""
        nodes, owner, _ = self._nodes(chars)
        leaf = self.node_arity[nodes] == 0
        return owner[leaf], self.node_label[nodes][leaf].long()

    def encode(self, chars: Tensor) -> Tensor:
        """s_x for table characters ``chars``: Eq. 4 bottom-up, or the flat ablation's mean."""
        nodes, owner, base = self._nodes(chars)
        label, kind = self.node_label[nodes].long(), self.node_arity[nodes]
        leaf = (kind == 0).nonzero().squeeze(1)
        leaf_state: Tensor = self.leaf_norm(self.component(label[leaf]))  # Eq. 1
        if self.flat:
            total = torch.zeros(len(chars), leaf_state.size(1), device=chars.device)
            total = total.index_add(0, owner[leaf], leaf_state)
            return total / torch.bincount(owner[leaf], minlength=len(chars)).unsqueeze(1)
        state = leaf_state.new_zeros(len(nodes), leaf_state.size(1)).index_copy(0, leaf, leaf_state)
        height, child = self.node_height[nodes], self.node_children[nodes].long() + base[:, None]
        for level in range(1, self.max_depth + 1):  # children always sit at a lower height
            for k in (2, 3):
                at = ((height == level) & (kind == k)).nonzero().squeeze(1)
                if len(at):
                    kids = state[child[at, :k]]  # (n, k, d_s)
                    h_cat = torch.cat([self.operator(label[at]), kids.flatten(1)], 1)  # Eq. 2
                    out = self.node_norm(F.gelu(self.compose[str(k)](h_cat)) + kids.mean(1))
                    state = state.index_copy(0, at, out)  # Eq. 3
        lengths = self.char_offsets[chars + 1] - self.char_offsets[chars]
        return state[torch.cumsum(lengths, 0) - 1]  # Eq. 4: the root is last in post-order

    def forward(self, struct_ids: Tensor) -> Tensor:
        """Structure embeddings for a tensor of structure ids, one tree pass per unique id."""
        unique, inverse = torch.unique(struct_ids, return_inverse=True)
        n_special = int((unique < FIRST_CHAR_ID).sum())
        chars = unique[n_special:] - FIRST_CHAR_ID
        table = torch.cat([self.special[unique[:n_special]], self.encode(chars)])
        return table[inverse]


class Fusion(nn.Linear):
    """Eq. 5: z = LayerNorm(W_f [e_tok; s_x] + b_f)."""

    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config.hidden_size + config.struct_dim, config.hidden_size)
        self.norm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if config.fusion_layernorm
            else nn.Identity()
        )

    def forward(self, e_tok: Tensor, s_x: Tensor) -> Tensor:  # type: ignore[override]
        z: Tensor = self.norm(super().forward(torch.cat([e_tok, s_x], -1)))
        return z


class CNMBertPreTrainedModel(BertPreTrainedModel):
    config_class = CNMBertConfig  # type: ignore[assignment, unused-ignore]
    config: CNMBertConfig
    if TYPE_CHECKING:  # Hugging Face resolves class annotations at import time
        bert: CNMBertModel

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, StructureEncoder):
            init.normal_(module.special, std=self.config.initializer_range)
            for buffer in module.buffers():
                init.zeros_(buffer)
        elif isinstance(module, Fusion):  # Identity+Zero (Section 4.4)
            d = self.config.hidden_size
            identity_zero = torch.cat([torch.eye(d), torch.zeros(d, self.config.struct_dim)], 1)
            init.copy_(module.weight, identity_zero)
            init.zeros_(module.bias)


class CNMBertModel(CNMBertPreTrainedModel, BertModel):
    """BERT whose input token embedding is fused with the structural embedding (Eqs. 5-6)."""

    structure: StructureEncoder
    fusion: Fusion

    def __init__(self, config: CNMBertConfig, add_pooling_layer: bool = True) -> None:
        super().__init__(config, add_pooling_layer)
        self.structure = StructureEncoder(config)
        self.fusion = Fusion(config)
        self.post_init()

    def forward(
        self, input_ids: Tensor | None = None, struct_ids: Tensor | None = None, **kwargs: Any
    ) -> Any:
        if not self.config.fuse_structure:
            return super().forward(input_ids=input_ids, **kwargs)
        if input_ids is None or struct_ids is None:
            raise ValueError("CNM-BERT needs input_ids and struct_ids; use CNMBertTokenizer")
        kwargs.pop("inputs_embeds", None)
        input_ids = input_ids.view(-1, input_ids.size(-1))
        e_tok = self.embeddings.word_embeddings(input_ids)
        s_x = self.structure(struct_ids.view(-1, struct_ids.size(-1)))
        # Eq. 6, e = z + p + g followed by BERT's LayerNorm and dropout, is BertEmbeddings on z
        return super().forward(inputs_embeds=self.fusion(e_tok, s_x), **kwargs)


def _with_cnm_encoder(model: CNMBertPreTrainedModel, config: CNMBertConfig) -> None:
    model.bert = CNMBertModel(config, add_pooling_layer=model.bert.pooler is not None)
    model.post_init()


class CNMBertForMaskedLM(CNMBertPreTrainedModel, BertForMaskedLM):  # type: ignore[misc]
    """MLM plus the auxiliary component-prediction loss of Section 3.5 and Eq. 14."""

    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config)
        self.aux_head = nn.Linear(config.struct_dim, config.num_components)  # g_psi
        _with_cnm_encoder(self, config)

    def aux_loss(self, struct_labels: Tensor) -> Tensor:
        """Eq. 14 averaged over masked positions whose gold character has a tree.

        ``struct_labels`` holds the gold structure id at masked positions and -100 elsewhere.
        The target embedding comes from the gold tree and never enters the Transformer.
        """
        gold = struct_labels[struct_labels >= FIRST_CHAR_ID] - FIRST_CHAR_ID
        if gold.numel() == 0:
            return self.aux_head.weight.sum() * 0.0
        chars, inverse = torch.unique(gold, return_inverse=True)
        logits = self.aux_head(self.bert.structure.encode(chars))  # g(s_tgt)
        owner, component = self.bert.structure.leaf_components(chars)
        log_p = F.logsigmoid(logits[owner, component])
        per_char = torch.zeros_like(logits[:, 0]).index_add(0, owner, log_p)
        per_char = per_char / torch.bincount(owner, minlength=len(chars))
        return -per_char[inverse].mean()

    def forward(self, struct_labels: Tensor | None = None, **kwargs: Any) -> MaskedLMOutput:
        output: MaskedLMOutput = super().forward(**kwargs)
        if (
            struct_labels is not None
            and self.config.aux_loss_weight > 0
            and output.loss is not None
        ):
            aux = self.config.aux_loss_weight * self.aux_loss(struct_labels)
            output.loss = output.loss + aux  # type: ignore[assignment, unused-ignore]
        return output


class CNMBertForSequenceClassification(CNMBertPreTrainedModel, BertForSequenceClassification):  # type: ignore[misc]
    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config)
        _with_cnm_encoder(self, config)


class CNMBertForTokenClassification(CNMBertPreTrainedModel, BertForTokenClassification):  # type: ignore[misc]
    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config)
        _with_cnm_encoder(self, config)


class CNMBertForQuestionAnswering(CNMBertPreTrainedModel, BertForQuestionAnswering):  # type: ignore[misc]
    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config)
        _with_cnm_encoder(self, config)


class CNMBertForMultipleChoice(CNMBertPreTrainedModel, BertForMultipleChoice):  # type: ignore[misc]
    def __init__(self, config: CNMBertConfig) -> None:
        super().__init__(config)
        _with_cnm_encoder(self, config)
