import pickle
from pathlib import Path

model_dir = Path("./saved_models/fnn_optuna/best_model")

with open(model_dir / "train_config.pkl", "rb") as f:
    cfg = pickle.load(f)[0]

print("input_dim:", cfg["input_dim"])