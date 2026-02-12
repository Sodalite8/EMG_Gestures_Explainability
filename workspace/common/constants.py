# ---- Directory Settings ----
# Raw data directory
RAW_DATA_DIR: str = "data/raw/"

# Preprocessed sample directories
PROCESSED_DATA_DIR1: str = "data/prep1/"
PROCESSED_DATA_DIR2: str = "data/prep2/"
PROCESSED_DATA_DIR3: str = "data/prep3/"

# Figure directories
FIGURE_DIR1: str = "figures/prep1/"
FIGURE_DIR2: str = "figures/prep2/"
FIGURE_DIR3: str = "figures/prep3/"
FIGURE_DIR_TRAINED_MODEL: str = "figures/trained_models/"
FIGURE_DIR_GRAD_CAM: str = "figures/grad_cam/"
FIGURE_DIR_IG: str = "figures/ig/"
FIGURE_DIR_IG_GLOBAL: str = "figures/global_ig/"

# Trained model directory
TRAINED_MODEL_DIR: str = "data/trained_models/"


# ---- Ninapro Dataset Profiles ----
# Subject IDs used in the project
ALL_SUBJECT_ID_SET: set[int] = {
    1, 2, 3, 5, 
    6, 7, 8, 9, 
    10, 12, 15, 16, 
    17, 21, 23, 24, 
    27, 29, 30, 31, 
    32, 33, 34, 37, 
    39, 40
}
ALL_SUBJECT_IDS: list[int] = sorted(list(ALL_SUBJECT_ID_SET))

TRAIN_SUBJECT_ID_SET: set[int] = {
    1, 2, 3, 6, 
    7, 8, 9, 10, 
    12, 15, 23, 24, 
    27, 29, 30, 31, 
    32, 34, 37, 40
}
TRAIN_SUBJECT_IDS: list[int] = sorted(list(TRAIN_SUBJECT_ID_SET))

TEST_SUBJECT_ID_SET: set[int] = ALL_SUBJECT_ID_SET - TRAIN_SUBJECT_ID_SET
TEST_SUBJECT_IDS: list[int] = sorted(list(TEST_SUBJECT_ID_SET))


# Target EMG channel IDs for classification
TARGET_EMG_CHANNEL_ID_SET: set[int] = {
    9, 10, 11, 12
}
TARGET_EMG_CHANNEL_IDS: list[int] = sorted(list(TARGET_EMG_CHANNEL_ID_SET))
TARGET_EMG_CHANNEL_NAMES: list[str] = [
    "Flexor Digitorum Superficialis", 
    "Extensor Digitorum", 
    "Biceps Brachii", 
    "Triceps Brachii"
]
TARGET_EMG_CHANNEL_NAMES_SHORT: list[str] = [
    "FDS", 
    "ED", 
    "BB", 
    "TB"
]

# Target gesture label IDs for classification
TARGET_LABEL_ID_SET: set[int] = {
    13, 14
}
TARGET_LABEL_IDS: list[int] = sorted(list(TARGET_LABEL_ID_SET))
TARGET_LABEL_NAMES: list[str] = [
    "Wrist Flexion",
    "Wrist Extension"
]
TARGET_LABEL_NAMES_SMALL: list[str] = [
    "wrist_flexion",
    "wrist_extension"
]

# Sampling frequency of EMG signals
FS: float = 2000.0


# ---- Preprocessing Constants ----
# EMG signal filtering parameters
EMG_FILTERING_LOWCUT: float = 20.0
EMG_FILTERING_HIGHCUT: float = 450.0
EMG_FILTERING_ORDER: int = 4

# EMG signal normalization parameters
EMG_NORMALIZATION_PERCENTILE: float = 99.99

# EMG signal CWT parameters
EMG_CWT_F_MIN: float = 20.0
EMG_CWT_F_MAX: float = 450.0
EMG_CWT_F_NUM: int = 64
EMG_CWT_WAVELET: str = "cmor1.5-1.0"

# EMG signal fixed length after preprocessing
EMG_FIXED_LENGTH: int = 256


# ---- Training Constants ----
# Training parameters
MAX_EPOCH: int = 25
BATCH_SIZE: int = 16
LR: float = 1e-4
DECAY: float = 1e-4

# Early stopping parameters
PATIENCE: int = 12

# Learning rate scheduler parameters
SCHEDULER_FACTOR: float = 0.5
SCHEDULER_PATIENCE: int = 5

# Model parameters
ENCODER_CNN_LAYER1_OUT_CHANNELS: int = 16
ENCODER_CNN_LAYER2_BLOCK_NUM: int = 2
ENCODER_CNN_LAYER2_OUT_CHANNELS: int = 32
ENCODER_CNN_LAYER3_BLOCK_NUM: int = 2
ENCODER_CNN_LAYER3_OUT_CHANNELS: int = 64
ENCODER_CNN_FINAL_LAYER_POOL_SIZE: tuple[int, int] = (1, 4)
DECODER_MLP_HIDDEN_DIM: int = 64
DECODER_MLP_DROPOUT: float = 0.1
