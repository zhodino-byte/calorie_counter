import os

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2


class CaloriesDataset(Dataset):
    def __init__(
        self,
        config,
        transforms,
        mass_mean=None,
        mass_std=None,
        cal_mean=None,
        cal_std=None,
        ds_type="train",
    ):
        if ds_type == "train":
            path = config.TRAIN_CSV
        elif ds_type == "val":
            path = config.VAL_CSV
        else:
            path = config.TEST_CSV

        self.df = pd.read_csv(path)
        self.image_cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
        self.transforms = transforms
        self.max_length = getattr(config, "MAX_TEXT_LENGTH", 64)

        if ds_type == "train":
            self.mass_mean = self.df["total_mass"].mean()
            self.mass_std = self.df["total_mass"].std()
            self.cal_mean = self.df["total_calories"].mean()
            self.cal_std = self.df["total_calories"].std()
        else:
            self.mass_mean = mass_mean
            self.mass_std = mass_std
            self.cal_mean = cal_mean
            self.cal_std = cal_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        ingredients = row["ingredients"]
        mass = (row["total_mass"] - self.mass_mean) / (self.mass_std + 1e-8)
        calories = (row["total_calories"] - self.cal_mean) / (self.cal_std + 1e-8)
        dish_id = row["dish_id"]

        img_path = os.path.join("data", "images", str(dish_id), "rgb.png")
        image = Image.open(img_path).convert("RGB")
        img = np.array(image)

        if self.transforms:
            img = self.transforms(image=img)["image"]

        text_tokens = self.tokenizer(
            ingredients,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "image": img,
            "input_ids": text_tokens["input_ids"].squeeze(0),
            "attention_mask": text_tokens["attention_mask"].squeeze(0),
            "mass": torch.tensor(mass, dtype=torch.float32),
            "calories": torch.tensor(calories, dtype=torch.float32),
        }
