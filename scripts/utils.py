import importlib.util
import random
from pathlib import Path
from typing import Optional

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torchmetrics
from tqdm import tqdm

from dataset import CaloriesDataset
from model import CaloriesModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(config, type="train"):
    size = config.SIZE
    seed = config.SEED
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    if type == "train":
        return A.Compose(
            [
                A.Resize(height=size, width=size),
                A.HorizontalFlip(),
                A.Affine(
                    scale=(0.8, 1.0),
                    rotate=(-10, 10),
                    translate_percent=(-0.1, 0.1),
                    shear=(-10, 10),
                    fill=0,
                    p=0.7,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.7,
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5,
                ),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                ToTensorV2(),
            ],
            seed=seed,
        )
    return A.Compose(
        [
            A.Resize(height=size, width=size),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            ToTensorV2(p=1.0),
        ],
    )


def change_ingredients_name(df_dishes: pd.DataFrame, df_ing: pd.DataFrame) -> pd.DataFrame:
    id_to_ingr = df_ing.set_index("id")["ingr"].to_dict()

    def row_to_names(cell: str) -> str:
        parts = [p.strip() for p in str(cell).split(";") if p.strip()]
        out = []
        for p in parts:
            if p.startswith("ingr_"):
                num = int(p.replace("ingr_", ""))
                out.append(id_to_ingr.get(num, p))
            else:
                out.append(p)
        return ", ".join(out)

    out = df_dishes.copy()
    out["ingredients"] = out["ingredients"].map(row_to_names)
    return out


def split_dataset(df: pd.DataFrame, val_ratio: float = 0.1, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    df_train_all = df[df["split"] != "test"].copy().reset_index(drop=True)
    df_test = df[df["split"] == "test"].copy().reset_index(drop=True)

    n = len(df_train_all)
    n_val = max(1, int(n * val_ratio))
    perm = rng.permutation(n)
    val_set = set(perm[:n_val])
    train_mask = [i not in val_set for i in range(n)]

    df_train = df_train_all.iloc[train_mask].drop(columns=["split"], errors="ignore")
    df_val = df_train_all.iloc[list(val_set)].drop(columns=["split"], errors="ignore")
    df_test = df_test.drop(columns=["split"], errors="ignore")

    Path("data").mkdir(parents=True, exist_ok=True)
    df_train.to_csv("data/train_dataset.csv", index=False)
    df_val.to_csv("data/val_dataset.csv", index=False)
    df_test.to_csv("data/test_dataset.csv", index=False)


def denormalize_predictions(predictions, cal_mean, cal_std):
    return predictions * cal_std + cal_mean


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_config_class(config_path: str):
    path = Path(config_path).resolve()
    spec = importlib.util.spec_from_file_location("user_train_config", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.Config


def train(config=None, config_path: Optional[str] = None):
    if config is None:
        if config_path is None:
            from config import Config as DefaultConfig

            config = DefaultConfig()
        else:
            Cfg = _load_config_class(config_path)
            config = Cfg()

    set_seed(config.SEED)

    device = _get_device()
    print(f"Device: {device}")

    model = CaloriesModel(config)
    model.to(device)

    head_params = list(model.regressor.parameters())
    optimizer = AdamW(
        [
            {"params": model.text_model.parameters(), "lr": config.TEXT_LR},
            {"params": model.image_model.parameters(), "lr": config.IMAGE_LR},
            {"params": model.text_proj.parameters(), "lr": config.REGRESSOR_LR},
            {"params": model.image_proj.parameters(), "lr": config.REGRESSOR_LR},
            {"params": head_params, "lr": config.REGRESSOR_LR},
        ]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        threshold=0.5,
        min_lr=1e-7,
    )

    criterion = nn.L1Loss()
    mae_metric = torchmetrics.MeanAbsoluteError().to(device)

    train_transforms = get_transforms(config)
    val_transforms = get_transforms(config, type="val")

    train_dataset = CaloriesDataset(config, train_transforms, ds_type="train")
    val_dataset = CaloriesDataset(
        config=config,
        transforms=val_transforms,
        mass_mean=train_dataset.mass_mean,
        mass_std=train_dataset.mass_std,
        cal_mean=train_dataset.cal_mean,
        cal_std=train_dataset.cal_std,
        ds_type="val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    best_mae = float("inf")
    save_path = Path(config.SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(config.EPOCHS):
        model.train()
        epoch_loss = 0.0
        progress_bar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}"
        )
        for batch in progress_bar:
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "image": batch["image"].to(device),
                "mass": batch["mass"].to(device),
            }
            calories = batch["calories"].to(device)

            optimizer.zero_grad()
            output = model(**inputs)
            loss = criterion(output, calories)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                batch_mae = torch.abs(
                    output * train_dataset.cal_std + train_dataset.cal_mean
                    - (calories * train_dataset.cal_std + train_dataset.cal_mean)
                ).mean()

            epoch_loss += loss.item()
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                batch_mae=f"{batch_mae.item():.2f}",
            )

        val_mae = validate(
            model,
            val_loader,
            device,
            train_dataset.cal_mean,
            train_dataset.cal_std,
            mae_metric,
        )
        scheduler.step(val_mae)

        avg_loss = epoch_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch + 1}/{config.EPOCHS} | train_L1: {avg_loss:.4f} | val_MAE (kcal): {val_mae:.4f}"
        )

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model, save_path)
            print(f"saved best checkpoint (val MAE={val_mae:.4f}) to {save_path}")

    print(f"Training finished. Best val MAE: {best_mae:.4f}")


def validate(model, val_loader, device, cal_mean, cal_std, mae_metric):
    model.eval()
    mae_metric.reset()
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            image = batch["image"].to(device)
            mass = batch["mass"].to(device)
            target = batch["calories"].to(device)
            pred = model(input_ids, attention_mask, image, mass)

            predictions = pred * cal_std + cal_mean
            actuals = target * cal_std + cal_mean
            mae_metric.update(predictions, actuals)

    return mae_metric.compute().item()
