import os
import re
import glob
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter

from src.config import (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    RANDOM_SEED,
    VAL_RATIO,
    LABEL2ID,
    ENTITY_TYPES,
)


def tokenize_with_offsets(text: str):
    """
    Tách câu thành các token theo regex \w+(?:[-./]\w+)*|[^\w\s] đi kèm tọa độ ký tự [start, end) trong câu gốc.
    Ví dụ: "Warfarin" -> ("Warfarin", 16, 24)
    """
    tokens = []
    for match in re.finditer(r"\w+(?:[-./]\w+)*|[^\w\s]", text):
        tokens.append((match.group(), match.start(), match.end()))
    return tokens


def parse_char_offsets(char_offset_str: str):
    """
    Chuyển chuỗi charOffset trong XML DDI (đóng 2 đầu) sang danh sách tuple [start, end).
    Hỗ trợ cả thực thể đứt quãng ngăn cách bởi dấu ';' (ví dụ: '10-15;25-30').
    """
    spans = []
    for part in char_offset_str.split(";"):
        part = part.strip()
        if "-" in part:
            start_str, end_str = part.split("-")
            # Trong DDI XML, end là inclusive nên cộng 1 để khớp chuẩn slice Python
            spans.append((int(start_str), int(end_str) + 1))
    return sorted(spans, key=lambda x: x[0])


def align_entities_to_bio(tokens_with_offsets, entities):
    """
    Ánh xạ danh sách thực thể trong câu sang chuỗi nhãn BIO tương ứng với từng token.
    """
    ner_tags = ["O"] * len(tokens_with_offsets)

    # Sắp xếp các entities theo độ dài giảm dần để ưu tiện các entities dài hơn trong trường hợp có overlap.
    sorted_entities = sorted(
        entities,
        key=lambda e: sum(end - start for start, end in e["spans"]),
        reverse=True,
    )

    for ent in sorted_entities:
        ent_type = ent["type"]
        if ent_type not in ENTITY_TYPES:
            continue

        matched_token_indices = []
        for idx, (_, tok_start, tok_end) in enumerate(tokens_with_offsets):
            # Kiểm tra xem token có giao với bất kỳ đoạn span nào của thực thể không
            for span_start, span_end in ent["spans"]:
                if max(tok_start, span_start) < min(tok_end, span_end):
                    matched_token_indices.append(idx)
                    break

        # Bỏ qua nếu vị trí đã được gán cho một thực thể dài hơn trước đó (overlap)
        if not matched_token_indices or any(ner_tags[i] != "O" for i in matched_token_indices):
            continue

        # Gán B- cho token đầu tiên và I- cho các token còn lại của thực thể
        for pos, tok_idx in enumerate(matched_token_indices):
            prefix = "B" if pos == 0 else "I"
            ner_tags[tok_idx] = f"{prefix}-{ent_type}"

    return ner_tags


def parse_single_xml_file(xml_path: str, source_name: str):
    """
    Đọc một file .xml và trích xuất toàn bộ các câu cùng nhãn BIO.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    doc_id = root.attrib.get("id", os.path.basename(xml_path))

    sentences_data = []
    for sentence_elem in root.findall("sentence"):
        sent_id = sentence_elem.attrib.get("id", "")
        text = sentence_elem.attrib.get("text", "")
        if not text.strip():
            continue

        entities = []
        for ent_elem in sentence_elem.findall("entity"):
            ent_type = ent_elem.attrib.get("type", "").lower()
            char_offset = ent_elem.attrib.get("charOffset", "")
            spans = parse_char_offsets(char_offset)
            if spans:
                entities.append({"type": ent_type, "spans": spans})

        tokens_with_offsets = tokenize_with_offsets(text)
        if not tokens_with_offsets:
            continue

        tokens = [t[0] for t in tokens_with_offsets]
        ner_tags = align_entities_to_bio(tokens_with_offsets, entities)
        ner_ids = [LABEL2ID[tag] for tag in ner_tags]

        sentences_data.append({
            "sentence_id": sent_id,
            "doc_id": doc_id,
            "source": source_name,
            "text": text,
            "tokens": tokens,
            "ner_tags": ner_tags,
            "ner_ids": ner_ids,
        })

    return {
        "doc_id": doc_id,
        "source": source_name,
        "sentences": sentences_data,
    }


def find_target_folders(raw_dir: str):
    """
    Tự động tìm đường dẫn chuẩn tới các thư mục Train và Test for DrugNER task.
    """
    paths = {
        "train_drugbank": None,
        "train_medline": None,
        "test_drugbank": None,
        "test_medline": None,
    }

    for root, dirs, _ in os.walk(raw_dir):
        norm_root = root.replace("\\", "/")
        if norm_root.endswith("Train/DrugBank"):
            paths["train_drugbank"] = root
        elif norm_root.endswith("Train/MedLine"):
            paths["train_medline"] = root
        elif "DrugNER" in norm_root and norm_root.endswith("/DrugBank"):
            paths["test_drugbank"] = root
        elif "DrugNER" in norm_root and norm_root.endswith("/MedLine"):
            paths["test_medline"] = root

    for key, val in paths.items():
        if val is None:
            raise FileNotFoundError(
                f"Không tìm thấy thư mục '{key}' bên trong '{raw_dir}'. "
                "Hãy kiểm tra lại cấu trúc giải nén của bộ dữ liệu DDI Corpus."
            )
    return paths


def load_documents_from_folder(folder_path: str, source_name: str):
    """
    Đọc tất cả file .xml trong một thư mục.
    """
    xml_files = sorted(glob.glob(os.path.join(folder_path, "*.xml")))
    documents = [parse_single_xml_file(f, source_name) for f in xml_files]
    return documents


def print_split_summary(split_name: str, sentences: list):
    """
    Thống kê dữ liệu trong tập train/val/test.
    """
    entity_counts = Counter()
    source_counts = Counter()
    for sent in sentences:
        source_counts[sent["source"]] += 1
        for tag in sent["ner_tags"]:
            if tag.startswith("B-"):
                entity_counts[tag[2:]] += 1

    print(f"\n--- TẬP {split_name.upper()} ---")
    print(f"Tổng số câu: {len(sentences)} (DrugBank: {source_counts['DrugBank']}, MedLine: {source_counts['MedLine']})")
    print(f"Số lượng thực thể: {dict(entity_counts)} | Tổng thực thể: {sum(entity_counts.values())}")


def build_and_save_dataset():
    """
    Hàm pipeline chính: Đọc XML -> Chia Train/Val (95%/5%) theo document -> Lưu JSON.
    """
    rng = random.Random(RANDOM_SEED)
    folder_paths = find_target_folders(DATA_RAW_DIR)

    # 1. Đọc dữ liệu Train (tách riêng 2 nguồn để tập val giữ tỷ lệ giống tập train)
    train_db_docs = load_documents_from_folder(folder_paths["train_drugbank"], "DrugBank")
    train_ml_docs = load_documents_from_folder(folder_paths["train_medline"], "MedLine")

    rng.shuffle(train_db_docs)
    rng.shuffle(train_ml_docs)

    val_db_count = max(1, int(len(train_db_docs) * VAL_RATIO))
    val_ml_count = max(1, int(len(train_ml_docs) * VAL_RATIO))

    val_docs = train_db_docs[:val_db_count] + train_ml_docs[:val_ml_count]
    train_docs = train_db_docs[val_db_count:] + train_ml_docs[val_ml_count:]

    # 2. Đọc dữ liệu Test (từ thư mục Test for DrugNER task)
    test_db_docs = load_documents_from_folder(folder_paths["test_drugbank"], "DrugBank")
    test_ml_docs = load_documents_from_folder(folder_paths["test_medline"], "MedLine")
    test_docs = test_db_docs + test_ml_docs

    # Trải phẳng danh sách tài liệu thành danh sách câu
    train_sentences = [s for doc in train_docs for s in doc["sentences"]]
    val_sentences = [s for doc in val_docs for s in doc["sentences"]]
    test_sentences = [s for doc in test_docs for s in doc["sentences"]]

    # 3. Lưu ra file JSON trong data/processed/
    splits = {
        "train": train_sentences,
        "val": val_sentences,
        "test": test_sentences,
    }

    for split_name, data in splits.items():
        out_path = os.path.join(DATA_PROCESSED_DIR, f"{split_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print_split_summary(split_name, data)

    print(f"\nHoàn tất! Dữ liệu đã được lưu tại thư mục: '{DATA_PROCESSED_DIR}'")


if __name__ == "__main__":
    build_and_save_dataset()
