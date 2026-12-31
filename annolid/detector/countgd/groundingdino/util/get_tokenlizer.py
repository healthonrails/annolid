import logging
import os

from transformers import (
    AutoTokenizer,
    BertConfig,
    BertModel,
    BertTokenizerFast,
    RobertaModel,
)

logger = logging.getLogger(__name__)


def _resolve_text_encoder_spec(text_encoder_type):
    if not isinstance(text_encoder_type, str):
        if hasattr(text_encoder_type, "text_encoder_type"):
            text_encoder_type = text_encoder_type.text_encoder_type
        elif isinstance(text_encoder_type, dict) and text_encoder_type.get(
            "text_encoder_type", False
        ):
            text_encoder_type = text_encoder_type.get("text_encoder_type")
        elif os.path.exists(text_encoder_type):
            text_encoder_type = os.fspath(text_encoder_type)
        else:
            raise ValueError(
                "Unknown type of text_encoder_type: {}".format(type(text_encoder_type))
            )
    return text_encoder_type


def get_tokenlizer(text_encoder_type):
    text_encoder_type = _resolve_text_encoder_spec(text_encoder_type)
    logger.debug("Loading CountGD tokenizer from %s", text_encoder_type)
    if os.path.isfile(text_encoder_type) and text_encoder_type.endswith(".json"):
        tokenizer = BertTokenizerFast(tokenizer_file=text_encoder_type)
    else:
        tokenizer = AutoTokenizer.from_pretrained(text_encoder_type)
    return tokenizer


def get_pretrained_language_model(text_encoder_type):
    text_encoder_type = _resolve_text_encoder_spec(text_encoder_type)
    if os.path.isfile(text_encoder_type) and text_encoder_type.endswith(".json"):
        from annolid.detector.countgd_runtime import BERT_BASE_UNCASED_CONFIG

        return BertModel(BertConfig(**BERT_BASE_UNCASED_CONFIG))
    if os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type):
        # CountGD checkpoints bundle all 199 BERT weights; construct from
        # config.json directly so we never waste 415 MB downloading or
        # loading duplicate model.safetensors before load_state_dict.
        config_path = os.path.join(text_encoder_type, "config.json")
        if os.path.isfile(config_path):
            return BertModel(BertConfig.from_json_file(config_path))
        return BertModel.from_pretrained(text_encoder_type)
    if text_encoder_type == "bert-base-uncased":
        from annolid.detector.countgd_runtime import BERT_BASE_UNCASED_CONFIG

        return BertModel(BertConfig(**BERT_BASE_UNCASED_CONFIG))
    if text_encoder_type == "roberta-base":
        return RobertaModel.from_pretrained(text_encoder_type)

    raise ValueError("Unknown text_encoder_type {}".format(text_encoder_type))
