import json
import os
import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from seqeval.metrics import accuracy_score, f1_score

from src.config import (
    OUTPUT_DIR,
    LOG_DIR,
    ID2LABEL,
    IGNORE_INDEX,
    LEARNING_RATE,
    HEAD_LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    EPOCHS,
    DEVICE,
)
from src.visualize import plot_learning_curve

CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
DEFAULT_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_version.pt")


def evaluate_val(model, val_loader, device=DEVICE):
    """
    Hàm đánh giá mô hình trên tập Validation sau mỗi epoch.
    Tính và in ra: Loss, Accuracy (cấp token) và F1-Macro (cấp thực thể).
    """
    model.eval()
    total_loss = 0.0
    all_true_tags = []
    all_pred_tags = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]
            logits = outputs["logits"]

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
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

    avg_loss = total_loss / max(len(val_loader), 1)
    val_accuracy = accuracy_score(all_true_tags, all_pred_tags)
    val_f1_macro = f1_score(
        all_true_tags,
        all_pred_tags,
        average="macro",
        zero_division=0,
    )

    print(
        f"  [Validation] Loss: {avg_loss:.4f} | "
        f"Accuracy: {val_accuracy:.4f} | "
        f"F1-Macro: {val_f1_macro:.4f}"
    )

    return {
        "loss": avg_loss,
        "accuracy": val_accuracy,
        "f1_macro": val_f1_macro,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    head_lr: float = None,
    weight_decay: float = WEIGHT_DECAY,
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    run_name: str = "biobert",
    device=DEVICE,
):
    """
    Vòng lặp huấn luyện chính:
    - Huấn luyện qua từng epoch và đánh giá trên tập val.
    - Lưu checkpoint đạt val F1-Macro cao nhất vào outputs/checkpoints/best_version.pt.
    - Lưu lịch sử train/val và vẽ biểu đồ learning curve từ src/visualize.py.
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    model.to(device)

    if head_lr is not None and hasattr(model, "bert"):
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        optimizer_grouped_parameters = [
            {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
        optimizer = AdamW(optimizer_grouped_parameters)
        print(f"Áp dụng Differential LR -> Backbone LR: {lr} | Head LR: {head_lr}")
    else:
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1_macro": [],
    }

    best_val_f1 = -1.0
    best_epoch = 0

    print(f"Bắt đầu huấn luyện [{run_name}] trên thiết bị: {device} ({epochs} epochs)")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_train_loss += loss.item()

        avg_train_loss = running_train_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}/{epochs} | [Train] Loss: {avg_train_loss:.4f}")

        # Đánh giá trên tập Validation
        val_metrics = evaluate_val(model, val_loader, device=device)

        # Lưu lịch sử các chỉ số
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1_macro"].append(val_metrics["f1_macro"])

        # Lưu lại trọng số mô hình tốt nhất theo F1-Macro trên tập Validation
        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"  --> Đã lưu checkpoint mới tốt nhất (Val F1-Macro = {best_val_f1:.4f}) "
                f"tại: {checkpoint_path}"
            )

        print("-" * 65)

    print(
        f"Hoàn tất huấn luyện [{run_name}]! "
        f"Best Val F1-Macro: {best_val_f1:.4f} tại Epoch {best_epoch}."
    )

    # Lưu lịch sử huấn luyện ra file JSON
    history_path = os.path.join(LOG_DIR, f"{run_name}_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Vẽ learning curve cho Loss và F1-Macro từ src/visualize.py
    plot_learning_curve(
        {"Train Loss": history["train_loss"], "Val Loss": history["val_loss"]},
        metric_name="Loss",
        title=f"Learning Curve - Loss ({run_name})",
        save_filename=f"{run_name}_loss_curve.png",
    )
    plot_learning_curve(
        history["val_f1_macro"],
        metric_name="F1-Macro",
        title=f"Learning Curve - Validation F1-Macro ({run_name})",
        save_filename=f"{run_name}_f1_curve.png",
    )

    return history
