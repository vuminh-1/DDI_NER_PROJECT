# DDI NER Project

Dự án nhận diện thực thể tên thuốc (Named Entity Recognition) trên bộ dữ liệu **DDI Corpus 2013**, so sánh hai mô hình:

- **Baseline**: BiLSTM 2 tầng (Embedding → BiLSTM → Linear Classifier)
- **Mô hình chính**: Fine-tuning [`dmis-lab/biobert-v1.1`](https://huggingface.co/dmis-lab/biobert-v1.1)

Bài toán gán nhãn theo chuẩn **BIO** với 4 loại thực thể: `drug`, `brand`, `group`, `drug_n` (tổng 9 nhãn + `O`).

Cả hai mô hình sử dụng **CrossEntropyLoss** tiêu chuẩn với `ignore_index=-100` để bỏ qua các token đặc biệt (`[CLS]`, `[SEP]`, `[PAD]`) và các subword phụ khi tính loss.

---

## Project Structure

```
DDI_NER_PROJECT/
├── data/
│   ├── raw/                        # Bộ dữ liệu DDI Corpus gốc
│   │   └── DDICorpus-2013/
│   └── processed/                  # train.json, val.json, test.json (tự động tạo)
├── notebooks/
│   ├── colab_runner.ipynb          # Notebook chạy toàn bộ pipeline trên Colab
│   ├── eda_exploration.ipynb       # Phân tích khám phá dữ liệu (EDA)
│   └── error_analysis.ipynb        # Phân tích lỗi sau khi đánh giá
├── outputs/
│   ├── checkpoints/                # Lưu trọng số tốt nhất (best_baseline.pt, best_version.pt)
│   ├── figures/                    # Biểu đồ learning curve, confusion matrix, EDA
│   ├── logs/                       # Lịch sử huấn luyện JSON
│   ├── error_analysis.csv          # Các câu dự đoán sai trên tập test
│   ├── model_comparison.json       # Bảng so sánh kết quả 2 mô hình
│   └── test_classification_report.txt
├── src/
│   ├── config.py                   # Toàn bộ hyperparameter và đường dẫn
│   ├── parse_xml.py                # Parse XML DDI Corpus → JSON (BIO tagging)
│   ├── dataset.py                  # DDINERDataset, DataLoader, tokenizer
│   ├── models.py                   # BaselineBiLSTMForNER, BioBERTForNER
│   ├── trainer.py                  # Vòng lặp huấn luyện, lưu checkpoint
│   ├── final_evaluation.py         # Đánh giá test, confusion matrix, error analysis
│   └── visualize.py                # Vẽ learning curve
├── main.py                         # Entry point chính
└── requirements.txt                # Các thư viện cần có
```

---

## Installation

```bash
pip install -r requirements.txt
```

Yêu cầu Python ≥ 3.9 và PyTorch ≥ 2.0. Nên dùng GPU T4 (CUDA) để huấn luyện BioBERT.

---

## Data & Pretrained Checkpoints

**Dữ liệu gốc** Đã có trong repository. Parse lại dữ liệu, processed data sẽ nằm ở:

```
data/processed/
```

`main.py` sẽ **tự động parse XML sang JSON** và lưu vào `data/processed/` nếu các file `train.json`, `val.json`, `test.json` chưa tồn tại. Để parse lại từ đầu, thêm flag `--reparse`.

**Trọng số pretrained trong báo cáo** (`best_baseline.pt`, `best_version.pt`) không được đẩy lên repository vì khá nặng. Để chạy `--mode eval_only` trên máy local, cần tải checkpoint BioBERT về và đặt tại:

```
outputs/checkpoints/best_version.pt
```
[`Want best_version weights to run from local? Click me`](https://drive.google.com/file/d/1UQvT4jd5IYiUKYI7iH_YIAnfZR2-Qke4/view?usp=sharing)
---

## Usage

> **Lưu ý:** Đảm bảo đang dùng đúng Python environment đã cài các package trong `requirements.txt`. Nếu dùng virtual env thì activate trước:
> ```bash
> .venv\Scripts\activate
> ```

### Chạy toàn bộ pipeline (Baseline BiLSTM + BioBERT + So sánh)

```bash
python main.py --mode all
```

### Chỉ huấn luyện và đánh giá Baseline BiLSTM

```bash
python main.py --mode baseline
```

### Chỉ fine-tune và đánh giá BioBERT

```bash
python main.py --mode biobert
```

### Chỉ đánh giá từ checkpoint đã có (không huấn luyện lại)

> Yêu cầu file `outputs/checkpoints/best_version.pt` đã tồn tại.

```bash
python main.py --mode eval_only
```

### Các tham số tùy chỉnh

| Tham số | Mặc định | Mô tả |
|---|---|---|
| `--baseline_epochs` | `15` | Số epoch huấn luyện Baseline BiLSTM |
| `--baseline_lr` | `1e-3` | Learning rate cho Baseline BiLSTM |
| `--biobert_epochs` | `6` | Số epoch fine-tune BioBERT |
| `--biobert_lr` | `1e-5` | Learning rate cho backbone BioBERT |
| `--head_lr` | `2.5e-4` | Learning rate cho classification head của BioBERT |
| `--reparse` | `False` | Ép parse lại XML dù `data/processed/` đã có file |

Ví dụ:

```bash
python main.py --mode biobert --biobert_epochs 10 --biobert_lr 2e-5 --head_lr 5e-4
```

---

## Chạy trên Google Colab

Mở và chạy notebook [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb). Notebook thực hiện lần lượt:

1. `git clone` repository và cài dependencies từ `requirements.txt`
2. Dùng `gdown` tải trọng số `best_version.pt` và `best_baseline.pt` từ Google Drive về `outputs/checkpoints/`, sau đó chạy `python main.py --mode eval_only`
3. *(Tùy chọn)* Chạy `python main.py` để train lại cả hai mô hình từ đầu

> Lưu ý: bộ dữ liệu DDI Corpus đã được đặt sẵn trong `data/raw/` trước khi chạy. Nếu chạy `--mode eval_only`, dữ liệu sẽ được tự động parse sang JSON.

---

## EDA and Error Analysis

### 1. EDA

Notebook [`notebooks/eda_exploration.ipynb`](notebooks/eda_exploration.ipynb) có thể chạy cả local và trên Google Colab, chỉ cần đảm bảo trong thư mục làm việc đã có `data/raw/`.

### 2. Error Analysis

Notebook [`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb) có thể chạy cả local và trên Google Colab, chỉ cần đảm bảo trong thư mục làm việc đã có sẵn file `outputs/error_analysis.csv`.
