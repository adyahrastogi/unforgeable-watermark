from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    eos_token:  int
    bit_number: int


# add new models here
MODELS = {
    "gpt2": ModelConfig(vocab_size=50257,  eos_token=50256,  bit_number=16),
    "qwen": ModelConfig(vocab_size=151936, eos_token=151645, bit_number=18),
}

# generator / detector shared hyperparams
WINDOW_SIZE = 5
GAMMA       = 0.5   # target watermark token ratio
DELTA       = 2.0   # logit bias for green tokens
TOP_K       = 20    # candidates evaluated per generation step

# training
GEN_NUM_SAMPLES = 5000
GEN_EPOCHS      = 300
GEN_BATCH_SIZE  = 32
GEN_LR          = 0.001

DET_NUM_SAMPLES = 10000
DET_EPOCHS      = 120
DET_BATCH_SIZE  = 64
DET_LR          = 0.001
SEQ_LEN         = 200   # tokens per sequence (training and generation)

# z-score threshold for detector inference (public baseline)
Z_THRESHOLDS = {
    "gpt2": 2.1,
    "qwen": 2.0,
}

# z-score threshold for labeling detector training data
# lower than inference threshold to get ~50/50 class balance
# (achieved green ratios are lower than targets due to cyclic context mismatch)
DET_LABEL_THRESHOLD = 1.0

# huggingface model names
HF_NAMES = {
    "gpt2": "openai-community/gpt2",
    "qwen": "Qwen/Qwen2.5-0.5B",
}

# paths
LOCAL_LLM_DIR  = "llm-models"
DATASET_PATHS  = {
    "c4":      "benchmark-data/c4.json",
    "dbpedia": "benchmark-data/dbpedia.json",
}
GENERATED_PATH = "benchmark-data/generated_{dataset}_{model}.json"
