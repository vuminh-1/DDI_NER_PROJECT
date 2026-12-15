import csv
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics import confusion_matrix

from src.config import (
    DATA_PROCESSED_DIR,
    OUTPUT_DIR,
    FIGURE_DIR,
    ID2LABEL,
    IGNORE_INDEX,
    MAX_LEN,
    BATCH_SIZE,
    DEVICE,
)
from src.dataset import DDINERDataset, get_tokenizer
from src.models import get_model

DEFAULT_CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "checkpoints", "best_version.pt")
BASE_LABELS = ["O", "drug", "brand", "group", "drug_n"]


def _to_base_label(bio_tag: str) -> str:
    """Chuyển nhãn BIO ('B-drug', 'I-drug', 'O') về 5 nhãn gốc."""
    return "O" if bio_tag == "O" else bio_tag.split("-", 1)[1]


def extract_entities(tokens, bio_tags):
    """
    Trích xuất danh sách cụm thực thể (chuỗi từ, loại thực thể) từ chuỗi nhãn BIO
    để hiển thị trực quan trong file phân tích lỗi CSV.
    """
    entities = []
    curr_tokens = []
    curr_type = None

    for tok, tag in zip(tokens, bio_tags):
        if tag.startswith("B-"):
            if curr_tokens:
                entities.append((" ".join(curr_tokens), curr_type))
            curr_tokens = [tok]
            curr_type = tag.split("-", 1)[1]
        elif tag.startswith("I-") and curr_type == tag.split("-", 1)[1]:
            curr_tokens.append(tok)
        else:
            if curr_tokens:
                entities.append((" ".join(curr_tokens), curr_type))
                curr_tokens = []
                curr_type = None

    if curr_tokens:
        entities.append((" ".join(curr_tokens), curr_type))

    if not entities:
        return "None"
    return " | ".join([f"{ent_text} ({ent_type})" for ent_text, ent_type in entities])


def plot_confusion_matrix_5class(all_true_tags, all_pred_tags, save_path: str):
    """
    Vẽ và lưu Confusion Matrix cho 5 lớp nhãn gốc [O, drug, brand, group, drug_n].
    Hiển thị cả số lượng token và tỷ lệ % chuẩn hóa theo hàng (Recall từng lớp).
    """
    y_true = [_to_base_label(tag) for seq in all_true_tags for tag in seq]
    y_pred = [_to_base_label(tag) for seq in all_pred_tags for tag in seq]

    cm = confusion_matrix(y_true, y_pred, labels=BASE_LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, where=row_sums != 0) * 100

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ theo nhãn thực tế (%)", fontsize=10.5)

    ax.set(
        xticks=np.arange(len(BASE_LABELS)),
        yticks=np.arange(len(BASE_LABELS)),
        xticklabels=BASE_LABELS,
        yticklabels=BASE_LABELS,
        xlabel="Nhãn mô hình dự đoán (Predicted)",
        ylabel="Nhãn thực tế (Ground Truth)",
        title="Confusion Matrix trên tập Test (5 nhãn gốc)",
    )
    ax.title.set_fontsize(13)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(11)
    ax.yaxis.label.set_fontsize(11)

    for i in range(len(BASE_LABELS)):
        for j in range(len(BASE_LABELS)):
            count = cm[i, j]
            pct = cm_norm[i, j]
            text_color = "white" if pct > 55 else "black"
            ax.text(
                j,
                i,
                f"{count:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Đã lưu Confusion Matrix tại: {save_path}")
    plt.show()


def run_final_evaluation(
    model_type: str = "biobert",
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    max_len: int = MAX_LEN,
    batch_size: int = BATCH_SIZE,
    device=DEVICE,
):
    """
    Đánh giá toàn diện mô hình tốt nhất trên tập Test:
    1. Nạp trọng số từ outputs/checkpoints/best_version.pt.
    2. Xuất bảng Precision, Recall, F1 theo từng thực thể [drug, brand, group, drug_n].
    3. Vẽ Confusion Matrix 5 nhãn gốc.
    4. Xuất toàn bộ các câu dự đoán sai ra outputs/error_analysis.csv.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số tại '{checkpoint_path}'. Hãy chạy huấn luyện trước."
        )

    # 1. Nạp dữ liệu Test (giữ nguyên thứ tự gốc với shuffle=False)
    test_json_path = os.path.join(DATA_PROCESSED_DIR, "test.json")
    tokenizer = get_tokenizer()
    test_dataset = DDINERDataset(test_json_path, tokenizer=tokenizer, max_len=max_len)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 2. Khởi tạo mô hình và nạp checkpoint tốt nhất
    model = get_model(model_type=model_type, vocab_size=tokenizer.vocab_size)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"Đã nạp trọng số mô hình [{model_type}] từ: {checkpoint_path}")
    print("=" * 70)

    # 3. Chạy dự đoán trên toàn bộ tập Test
    all_true_tags = []
    all_pred_tags = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs["logits"], dim=-1).cpu().numpy()
            label_ids = labels.cpu().numpy()

            for pred_seq, label_seq in zip(preds, label_ids):
                true_tags = []
                pred_tags = []
                for p_id, l_id in zip(pred_seq, label_seq):
                    if l_id == IGNORE_INDEX:
                        continue
                    true_tags.append(ID2LABEL[int(l_id)])
                    pred_tags.append(ID2LABEL[int(p_id)])
                all_true_tags.append(true_tags)
                all_pred_tags.append(pred_tags)

    # 4. Báo cáo chi tiết bằng seqeval
    report_str = classification_report(
        all_true_tags,
        all_pred_tags,
        digits=4,
        zero_division=0,
    )
    macro_p = precision_score(all_true_tags, all_pred_tags, average="macro", zero_division=0)
    macro_r = recall_score(all_true_tags, all_pred_tags, average="macro", zero_division=0)
    macro_f1 = f1_score(all_true_tags, all_pred_tags, average="macro", zero_division=0)

    print("KẾT QUẢ ĐÁNH GIÁ CHI TIẾT TRÊN TẬP TEST (SEQEVAL - STRICT ENTITY MATCH):")
    print(report_str)
    print(
        f"Tổng hợp Macro-Average -> Precision: {macro_p:.4f} | "
        f"Recall: {macro_r:.4f} | F1-Macro: {macro_f1:.4f}"
    )
    print("=" * 70)

    report_txt_path = os.path.join(OUTPUT_DIR, "test_classification_report.txt")
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(report_str)
        f.write(
            f"\nMacro-Average -> Precision: {macro_p:.4f} | "
            f"Recall: {macro_r:.4f} | F1-Macro: {macro_f1:.4f}\n"
        )
    print(f"Đã lưu báo cáo chỉ số tại: {report_txt_path}")

    # 5. Vẽ Confusion Matrix
    cm_save_path = os.path.join(FIGURE_DIR, "test_confusion_matrix.png")
    plot_confusion_matrix_5class(all_true_tags, all_pred_tags, save_path=cm_save_path)

    # 6. Lọc các câu dự đoán sai và xuất ra outputs/error_analysis.csv
    error_rows = []
    for sample, true_tags, pred_tags in zip(
        test_dataset.samples, all_true_tags, all_pred_tags
    ):
        if true_tags != pred_tags:
            eval_tokens = sample["tokens"][: len(true_tags)]
            diff_tokens = [
                f"{tok} [True:{t} | Pred:{p}]"
                for tok, t, p in zip(eval_tokens, true_tags, pred_tags)
                if t != p
            ]

            error_rows.append(
                {
                    "sentence_id": sample["sentence_id"],
                    "doc_id": sample["doc_id"],
                    "source": sample["source"],
                    "text": " ".join(sample["text"].split()),
                    "true_entities": extract_entities(eval_tokens, true_tags),
                    "pred_entities": extract_entities(eval_tokens, pred_tags),
                    "mismatched_tokens": " | ".join(diff_tokens),
                }
            )

    error_csv_path = os.path.join(OUTPUT_DIR, "error_analysis.csv")
    fieldnames = [
        "sentence_id",
        "doc_id",
        "source",
        "text",
        "true_entities",
        "pred_entities",
        "mismatched_tokens",
    ]
    with open(error_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(error_rows)

    total_test = len(test_dataset.samples)
    total_err = len(error_rows)
    print(
        f"Phân tích lỗi: {total_err}/{total_test} câu có ít nhất 1 lỗi dự đoán "
        f"({total_err / max(total_test, 1) * 100:.2f}%)."
    )
    print(f"Đã xuất danh sách câu lỗi tại: {error_csv_path}")

    return {
        "precision_macro": macro_p,
        "recall_macro": macro_r,
        "f1_macro": macro_f1,
        "error_count": total_err,
    }


if __name__ == "__main__":
    run_final_evaluation(model_type="biobert")
