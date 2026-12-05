"""CNM-BERT: a drop-in structural embedding for Chinese characters via IDS trees."""

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from .configuration_cnm_bert import CNMBertConfig
from .modeling_cnm_bert import (
    CNMBertForMaskedLM,
    CNMBertForMultipleChoice,
    CNMBertForQuestionAnswering,
    CNMBertForSequenceClassification,
    CNMBertForTokenClassification,
    CNMBertModel,
)
from .tokenization_cnm_bert import CNMBertTokenizer

AutoConfig.register(CNMBertConfig.model_type, CNMBertConfig)
AutoTokenizer.register(CNMBertConfig, fast_tokenizer_class=CNMBertTokenizer)
for auto, model in (
    (AutoModel, CNMBertModel),
    (AutoModelForMaskedLM, CNMBertForMaskedLM),
    (AutoModelForSequenceClassification, CNMBertForSequenceClassification),
    (AutoModelForTokenClassification, CNMBertForTokenClassification),
    (AutoModelForQuestionAnswering, CNMBertForQuestionAnswering),
    (AutoModelForMultipleChoice, CNMBertForMultipleChoice),
):
    auto.register(CNMBertConfig, model)

__all__ = [
    "CNMBertConfig",
    "CNMBertForMaskedLM",
    "CNMBertForMultipleChoice",
    "CNMBertForQuestionAnswering",
    "CNMBertForSequenceClassification",
    "CNMBertForTokenClassification",
    "CNMBertModel",
    "CNMBertTokenizer",
]
