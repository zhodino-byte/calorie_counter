"""Training configuration and paths to data / artifacts."""


class Config:
    SEED = 42

    DATA_ROOT = "data"
    TRAIN_CSV = "data/train_dataset.csv"
    VAL_CSV = "data/val_dataset.csv"
    TEST_CSV = "data/test_dataset.csv"

    TEXT_MODEL_NAME = "bert-base-uncased"
    IMAGE_MODEL_NAME = "vit_base_patch16_224.augreg_in21k_ft_in1k"

    TEXT_MODEL_UNFREEZE = "encoder.layer.10|encoder.layer.11|pooler"
    IMAGE_MODEL_UNFREEZE = "blocks.10|blocks.11|norm"

    BATCH_SIZE = 4
    TEXT_LR = 5e-6
    IMAGE_LR = 5e-6
    REGRESSOR_LR = 1e-3

    EPOCHS = 20
    DROPOUT = 0.3
    HIDDEN_DIM = 512
    MAX_TEXT_LENGTH = 64

    SIZE = 224
    VAL_RATIO = 0.1

    SAVE_PATH = "data/best_model.pth"
