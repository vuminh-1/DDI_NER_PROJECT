import os
import torch


# ĐƯỜNG DẪN THƯ MỤC DỰ ÁN
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

for directory in [DATA_PROCESSED_DIR, FIGURE_DIR, LOG_DIR]:
    os.makedirs(directory, exist_ok=True)


# ĐỊNH NGHĨA NHÃN CHUẨN BIO
ENTITY_TYPES = ["drug", "brand", "group", "drug_n"]
LABEL_LIST = [
    "O",
    "B-drug", "I-drug",
    "B-brand", "I-brand",
    "B-group", "I-group",
    "B-drug_n", "I-drug_n",
]

LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}
NUM_LABELS = len(LABEL_LIST)

# Nhãn đặc biệt để PyTorch CrossEntropyLoss bỏ qua [CLS], [SEP], [PAD] và subword phụ
IGNORE_INDEX = -100


# HYPERPARAMETERS
RANDOM_SEED = 42
VAL_RATIO = 0.05

MODEL_NAME = "dmis-lab/biobert-v1.1"
MAX_LEN = 128              
BATCH_SIZE = 16           
LEARNING_RATE = 1.5e-5     # Learning rate cho Backbone
HEAD_LEARNING_RATE = 5e-4  # Learning rate cho Classification Head
WEIGHT_DECAY = 0.05
WARMUP_RATIO = 0.1
EPOCHS = 6                 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
