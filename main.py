import argparse
import json
import os
import random
import numpy as np
import torch

from src.config import (
    DATA_PROCESSED_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    BATCH_SIZE,
    MAX_LEN,
    LEARNING_RATE,
    HEAD_LEARNING_RATE,
    EPOCHS,
    DEVICE,
)
from src.parse_xml import build_and_save_dataset
from src.dataset import get_tokenizer, create_dataloaders
from src.models import get_model
from src.trainer import train_model
from src.final_evaluation import run_final_evaluation


def set_seed(seed: int = RANDOM_SEED):
    """Cố định toàn bộ random seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_processed_data(force_reparse: bool = False):
    """Kiểm tra 3 file JSON trong data/processed/. Tự động parse XML nếu chưa tồn tại."""
    required_files = ["train.json", "val.json", "test.json"]
    missing = [
        f for f in required_files
        if not os.path.exists(os.path.join(DATA_PROCESSED_DIR, f))
    ]

    if force_reparse or missing:
        print("Đang xử lý dữ liệu XML sang JSON...")
        build_and_save_dataset()
    else:
        print("Đã tìm thấy đầy đủ train.json, val.json, test.json trong data/processed/.")


def main():
    parser = argparse.ArgumentParser(
        description="Train hoặc Evaluate Baseline BiLSTM hoặc/và BioBERT"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "baseline", "biobert", "eval_only"],
        help="Chế độ chạy: 'all', 'baseline', 'biobert', hoặc 'eval_only'",
    )
    parser.add_argument(
        "--reparse",
        action="store_true",
        help="Parse data từ XML sang JSON kể cả khi file đã tồn tại",
    )
    parser.add_argument(
        "--baseline_epochs",
        type=int,
        default=15,
        help="Số epoch huấn luyện cho mô hình Baseline BiLSTM (mặc định: 15)",
    )
    parser.add_argument(
        "--baseline_lr",
        type=float,
        default=1e-3,
        help="Learning rate cho Baseline BiLSTM (mặc định: 1e-3)",
    )
    parser.add_argument(
        "--biobert_epochs",
        type=int,
        default=EPOCHS,
        help=f"Số epoch fine-tune cho BioBERT (mặc định: {EPOCHS})",
    )
    parser.add_argument(
        "--biobert_lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate cho BioBERT (mặc định: {LEARNING_RATE})",
    )
    parser.add_argument(
        "--head_lr",
        type=float,
        default=HEAD_LEARNING_RATE,
        help=f"Learning rate cho tầng classification head của BioBERT (mặc định: {HEAD_LEARNING_RATE})",
    )
    args = parser.parse_args()

    # 1. Cố định Seed & Kiểm tra dữ liệu
    set_seed(RANDOM_SEED)
    print(f"Thiết bị sử dụng: {DEVICE} | Random Seed: {RANDOM_SEED}")
    ensure_processed_data(force_reparse=args.reparse)

    # 2. Khởi tạo Tokenizer và DataLoaders
    tokenizer = get_tokenizer()
    train_loader, val_loader, _ = create_dataloaders(
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        max_len=MAX_LEN,
        seed=RANDOM_SEED,
    )
    print(
        f"Đã nạp DataLoaders (Train batches: {len(train_loader)}, "
        f"Val batches: {len(val_loader)}, MAX_LEN={MAX_LEN}, BATCH_SIZE={BATCH_SIZE})"
    )
    print("Hàm mất mát (Loss): CrossEntropyLoss tiêu chuẩn")
    print("=" * 75)

    checkpoint_dir = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    baseline_ckpt = os.path.join(checkpoint_dir, "best_baseline.pt")
    biobert_ckpt = os.path.join(checkpoint_dir, "best_version.pt")

    comparison_results = {}

    # 3. Huấn luyện & Đánh giá Baseline BiLSTM
    if args.mode in ["all", "baseline"]:
        print("\n>>> HUẤN LUYỆN MÔ HÌNH BASELINE (BiLSTM) <<<")
        set_seed(RANDOM_SEED)
        baseline_model = get_model(
            model_type="baseline",
            vocab_size=tokenizer.vocab_size,
        )
        train_model(
            model=baseline_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.baseline_epochs,
            lr=args.baseline_lr,
            checkpoint_path=baseline_ckpt,
            run_name="baseline_bilstm",
            device=DEVICE,
        )

        print("\n>>> ĐÁNH GIÁ BASELINE TRÊN TẬP TEST <<<")
        base_metrics = run_final_evaluation(
            model_type="baseline",
            checkpoint_path=baseline_ckpt,
            device=DEVICE,
        )
        comparison_results["Baseline_BiLSTM"] = base_metrics

    # 4. Huấn luyện BioBERT (Mô hình chính)
    if args.mode in ["all", "biobert"]:
        print("\n>>> FINE-TUNE MÔ HÌNH CHÍNH (BioBERT) <<<")
        set_seed(RANDOM_SEED)
        # Tạo mới DataLoaders để reset Generator về trạng thái ban đầu (không bị ảnh hưởng bởi Baseline)
        train_loader, val_loader, _ = create_dataloaders(
            tokenizer=tokenizer,
            batch_size=BATCH_SIZE,
            max_len=MAX_LEN,
            seed=RANDOM_SEED,
        )
        biobert_model = get_model(model_type="biobert")
        train_model(
            model=biobert_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.biobert_epochs,
            lr=args.biobert_lr,
            head_lr=args.head_lr,
            checkpoint_path=biobert_ckpt,
            run_name="biobert",
            device=DEVICE,
        )

    # 5. Đánh giá cuối cùng trên tập Test cho BioBERT
    if args.mode in ["all", "biobert", "eval_only"]:
        print("\n>>> ĐÁNH GIÁ CUỐI CÙNG BioBERT TRÊN TẬP TEST <<<")
        bert_metrics = run_final_evaluation(
            model_type="biobert",
            checkpoint_path=biobert_ckpt,
            device=DEVICE,
        )
        comparison_results["BioBERT"] = bert_metrics

    # 6. In & Lưu bảng so sánh tổng hợp khi chạy cả 2 mô hình
    if len(comparison_results) == 2:
        print("\n" + "=" * 75)
        print("BẢNG SO SÁNH HIỆU NĂNG TRÊN TẬP TEST (BASELINE vs BioBERT)")
        print("=" * 75)
        print(f"{'Mô hình':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Macro':<10} | {'Số câu lỗi':<10}")
        print("-" * 75)
        for name, m in comparison_results.items():
            print(
                f"{name:<20} | {m['precision_macro']:<10.4f} | "
                f"{m['recall_macro']:<10.4f} | {m['f1_macro']:<10.4f} | {m['error_count']:<10}"
            )
        print("=" * 75)

        comp_path = os.path.join(OUTPUT_DIR, "model_comparison.json")
        with open(comp_path, "w", encoding="utf-8") as f:
            json.dump(comparison_results, f, indent=2)
        print(f"Đã lưu kết quả so sánh tại: {comp_path}")


if __name__ == "__main__":
    main()
