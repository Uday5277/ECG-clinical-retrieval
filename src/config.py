import os

# ── Paths ──────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RECORDS_DIR     = os.path.join(DATA_DIR, "records100")   # using 100Hz (lighter)
CSV_PATH        = os.path.join(DATA_DIR, "ptbxl_database.csv")
SCP_PATH        = os.path.join(DATA_DIR, "scp_statements.csv")
EMBEDDINGS_DIR  = os.path.join(BASE_DIR, "embeddings")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

# ── ECG Signal Settings ────────────────────────────────
SAMPLING_RATE   = 100          # Hz — we use the 100Hz version
NUM_LEADS       = 12           # always 12 for PTB-XL
SIGNAL_LENGTH   = 1000         # 10 seconds × 100Hz = 1000 time steps

# ── Model Settings ─────────────────────────────────────
ECG_EMBED_DIM   = 512          # output embedding size from ECG encoder
TEXT_EMBED_DIM  = 512          # output embedding size from text encoder
TEXT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# ── Training Settings ──────────────────────────────────
BATCH_SIZE      = 32
LEARNING_RATE   = 1e-4
NUM_EPOCHS      = 20
TEMPERATURE     = 0.07         # contrastive loss temperature

# ── Retrieval Settings ─────────────────────────────────
TOP_K           = 10           # how many results to retrieve

# ── Severity Scores (for re-ranker) ───────────────────
# Higher = more severe/urgent diagnosis
SEVERITY_MAP = {
    "MI"   : 5,   # Myocardial Infarction
    "STTC" : 4,   # ST/T Change
    "CD"   : 3,   # Conduction Disturbance
    "HYP"  : 2,   # Hypertrophy
    "NORM" : 0,   # Normal
}

# ── Train/Test Split ───────────────────────────────────
# PTB-XL uses folds 1-8 for train, 9 for val, 10 for test
TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7, 8]
VAL_FOLD    = 9
TEST_FOLD   = 10