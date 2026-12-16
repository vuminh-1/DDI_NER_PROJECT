import json
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from src.config import (
    DATA_PROCESSED_DIR,
    MODEL_NAME,
    MAX_LEN,
    BATCH_SIZE,
    IGNORE_INDEX,
    RANDOM_SEED,
)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DDINERDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_len=MAX_LEN):
        with open(json_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def _align_labels(self, word_ids, ner_ids):
        """
        Căn chỉnh danh sách nhãn cấp độ từ (ner_ids) theo danh sách subword (word_ids).
        Chỉ giữ nhãn ở subword đầu tiên của mỗi từ; gán IGNORE_INDEX (-100) cho
        các subword tiếp theo và các token đặc biệt ([CLS], [SEP], [PAD]).
        """
        aligned_labels = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(IGNORE_INDEX)
            elif word_idx != previous_word_idx:
                aligned_labels.append(ner_ids[word_idx])
            else:
                aligned_labels.append(IGNORE_INDEX)
            previous_word_idx = word_idx

        return aligned_labels

    def __getitem__(self, idx):
        item = self.samples[idx]
        tokens = item["tokens"]
        ner_ids = item["ner_ids"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        word_ids = encoding.word_ids(batch_index=0)
        labels = self._align_labels(word_ids, ner_ids)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def get_tokenizer(model_name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def create_dataloaders(
    tokenizer=None,
    batch_size=BATCH_SIZE,
    max_len=MAX_LEN,
    seed=RANDOM_SEED,
):
    if tokenizer is None:
        tokenizer = get_tokenizer()

    train_dataset = DDINERDataset(
        os.path.join(DATA_PROCESSED_DIR, "train.json"),
        tokenizer,
        max_len,
    )
    val_dataset = DDINERDataset(
        os.path.join(DATA_PROCESSED_DIR, "val.json"),
        tokenizer,
        max_len,
    )
    test_dataset = DDINERDataset(
        os.path.join(DATA_PROCESSED_DIR, "test.json"),
        tokenizer,
        max_len,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    tok = get_tokenizer()
    train_loader, val_loader, test_loader = create_dataloaders(tok)
    batch = next(iter(train_loader))
    print("Batch input_ids shape:", batch["input_ids"].shape)
    print("Batch attention_mask shape:", batch["attention_mask"].shape)
    print("Batch labels shape:", batch["labels"].shape)
