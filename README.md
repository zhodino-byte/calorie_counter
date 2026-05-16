# Calorie Counter — meal calorie prediction

Multimodal model (ViT + BERT + portion mass) for regressing `total_calories` from a photo and ingredient text.

Checkpoints are written to `SAVE_PATH` in the config (default: `data/best_model.pth`).

## Results

On the test split we reached **MAE ≈ 40.8 kcal** (target MAE &lt; 50). Details and plots appear in `notebook.ipynb` after you run the cells.

## Metrics and loss

Regression: final layer is a single linear output with no activation after it; training uses `nn.L1Loss()` (MAE in normalized target space; validation reports MAE in kcal after denormalization).
