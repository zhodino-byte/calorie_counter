import timm
import torch
from torch import nn
from transformers import AutoModel


class CaloriesModel(nn.Module):
    """Multimodal calorie regression: text + image + mass."""

    def __init__(self, config):
        super().__init__()

        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        self.set_requires_grad(self.text_model, config.TEXT_MODEL_UNFREEZE)

        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0,
        )
        self.set_requires_grad(self.image_model, config.IMAGE_MODEL_UNFREEZE)

        text_hidden = self.text_model.config.hidden_size
        self.text_proj = nn.Sequential(
            nn.Linear(text_hidden, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
        )

        image_dim = self.image_model.num_features
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
        )

        proj_dim = 256
        combined_dim = proj_dim + proj_dim + 1
        hidden_dim = config.HIDDEN_DIM

        self.regressor = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(hidden_dim, 1)
        )
    def set_requires_grad(self, module, unfreeze_pattern, verbose=False):
        if len(unfreeze_pattern) == 0:
            for _, param in module.named_parameters():
                param.requires_grad = False
            return

        pattern = unfreeze_pattern.split("|")

        for name, param in module.named_parameters():
            if any(name.startswith(p) for p in pattern):
                param.requires_grad = True
                if verbose:
                    print(f"Unfrozen layer: {name}")
            else:
                param.requires_grad = False

    def forward(self, input_ids=None, attention_mask=None, image=None, mass=None):
        text_features = self.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]
        image_features = self.image_model(image)

        text_emb = self.text_proj(text_features)
        image_emb = self.image_proj(image_features)

        features = torch.cat(
            [text_emb, image_emb, mass.unsqueeze(1)],
            dim=1,
        )

        calories = self.regressor(features)

        return calories.squeeze(1)
