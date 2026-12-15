import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForTokenClassification

from src.config import (
    MODEL_NAME,
    NUM_LABELS,
    ID2LABEL,
    LABEL2ID,
    IGNORE_INDEX,
)


class BaselineBiLSTMForNER(nn.Module):
    """
    Mô hình Baseline: Embedding + BiLSTM 2 tầng + Linear Classifier.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_labels: int = NUM_LABELS,
        dropout_rate: float = 0.3,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.num_labels = num_labels

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_token_id,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        embeds = self.dropout(self.embedding(input_ids))
        lstm_out, _ = self.lstm(embeds)
        logits = self.classifier(self.dropout(lstm_out))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.num_labels),
                labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )

        return {"loss": loss, "logits": logits}


class BioBERTForNER(nn.Module):
    """
    Mô hình chính: Fine-tune BioBERT cho Token Classification.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_labels: int = NUM_LABELS,
        dropout_rate: float = 0.15,
    ):
        super().__init__()
        self.num_labels = num_labels

        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            hidden_dropout_prob=dropout_rate,
            attention_probs_dropout_prob=dropout_rate,
        )
        self.bert = AutoModelForTokenClassification.from_pretrained(
            model_name,
            config=config,
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs.logits

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.num_labels),
                labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )

        return {"loss": loss, "logits": logits}


def get_model(model_type: str = "biobert", vocab_size: int = 30522):
    """
    Hàm khởi tạo mô hình theo tên ('baseline' hoặc 'biobert').
    """
    model_type = model_type.lower().strip()
    if model_type == "baseline":
        return BaselineBiLSTMForNER(vocab_size=vocab_size)
    elif model_type == "biobert":
        return BioBERTForNER(model_name=MODEL_NAME)
    else:
        raise ValueError(
            f"Không hỗ trợ model_type='{model_type}'. Hãy chọn 'baseline' hoặc 'biobert'."
        )
