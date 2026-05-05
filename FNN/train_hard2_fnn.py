import warnings
from pathlib import Path
import random
import shutil
import pickle

import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from gnn.fnn_models import SoftFNN

warnings.filterwarnings("ignore")


class HardLabelFNNDataset(Dataset):

    def __init__(self, npz_path, num_actions=2030):
        self.npz_path = Path(npz_path)
        self.num_actions = int(num_actions)

        data = np.load(self.npz_path, allow_pickle=True)

        if "x" in data:
            x = data["x"].astype(np.float32)
        elif "X" in data:
            x = data["X"].astype(np.float32)
        else:
            raise KeyError(
                f"{self.npz_path} must contain key 'x' or 'X'. "
                f"Available keys: {list(data.keys())}"
            )

        if "y" not in data:
            raise KeyError(
                f"{self.npz_path} must contain key 'y'. "
                f"Available keys: {list(data.keys())}"
            )

        y = data["y"]

        if x.ndim != 2:
            raise ValueError(f"x must be 2D, got shape {x.shape}")

        if y.ndim != 1:
            raise ValueError(
                f"{self.npz_path} must contain true hard labels with y shape [N]. "
                f"Got y shape {y.shape}."
            )

        y = y.astype(np.int64).reshape(-1)

        if x.shape[0] != y.shape[0]:
            raise ValueError(f"x and y mismatch: x={x.shape}, y={y.shape}")

        if y.min() < 0 or y.max() >= self.num_actions:
            raise ValueError(
                f"Invalid label range in {self.npz_path}: "
                f"min={y.min()}, max={y.max()}, expected [0, {self.num_actions - 1}]"
            )

        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()

        print(
            f"[Loaded hard-label data] {self.npz_path} | "
            f"x={self.x.shape}, y={self.y.shape}, "
            f"label min={self.y.min().item()}, label max={self.y.max().item()}"
        )

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()

    losses = []
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = loss_fn(logits, y)

        losses.append(loss.item())

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

    val_loss = float(np.mean(losses)) if losses else float("inf")
    val_acc = correct / max(total, 1)

    return val_loss, val_acc


def train_hard_fnn(
    train_path,
    val_path,
    target_model_path,
    cfg,
    epochs=10,
):
    train_path = Path(train_path)
    val_path = Path(val_path)
    target_model_path = Path(target_model_path)
    target_model_path.mkdir(parents=True, exist_ok=True)

    if not train_path.exists():
        raise FileNotFoundError(f"Train npz not found: {train_path}")

    if not val_path.exists():
        raise FileNotFoundError(f"Val npz not found: {val_path}")

    batch_size = int(cfg.get("batch_size", 256))
    num_actions = int(cfg.get("output_dim", 2030))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"Train data: {train_path}")
    print(f"Val data:   {val_path}")
    print("Scaler: None because input npz files are already normalized.")
    print("Hard-label mode: true hard labels only; no soft-label argmax conversion.")

    train_ds = HardLabelFNNDataset(train_path, num_actions=num_actions)
    val_ds = HardLabelFNNDataset(val_path, num_actions=num_actions)

    cfg["input_dim"] = int(train_ds.x.shape[1])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = SoftFNN(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        **cfg.get("kwargs_algorithm", {"lr": 1e-3, "weight_decay": 1e-5}),
    )

    scheduler = None
    scheduler_type = None
    sched_cfg = cfg.get("lr_scheduler")

    if isinstance(sched_cfg, dict):
        scheduler_type = sched_cfg.get("type")
        if scheduler_type == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                **sched_cfg.get("params", {}),
            )
        elif scheduler_type == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                **sched_cfg.get("params", {}),
            )
        elif scheduler_type == "LinearLR":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                **sched_cfg.get("params", {}),
            )
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    train_losses = []
    val_losses = []
    val_accs = []

    best_val = float("inf")
    patience = int(cfg.get("early_stop_patience", 0))
    bad_epochs = 0

    with open(target_model_path / "train_config.pkl", "wb") as f:
        pickle.dump([cfg], f)

    for epoch in range(epochs):
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            losses.append(loss.item())

        train_loss = float(np.mean(losses)) if losses else float("inf")
        val_loss, val_acc = validate(model, val_loader, loss_fn, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        before_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            if scheduler_type == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        after_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:04d} | "
            f"train CE {train_loss:.6f} | "
            f"val CE {val_loss:.6f} | "
            f"val acc {val_acc:.4f} | "
            f"lr {before_lr:.6g}->{after_lr:.6g}"
        )

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), target_model_path / "model.pt")
        else:
            bad_epochs += 1

        with open(target_model_path / "loss_report.pkl", "wb") as f:
            pickle.dump([train_losses, val_losses, val_accs], f)

        if patience > 0 and bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}; best val CE={best_val:.6f}")
            break

    print(f"Best val CE: {best_val:.6f}")
    print(f"Model saved to: {target_model_path / 'model.pt'}")

    return train_losses, val_losses, val_accs


def objective(trial):
    DATA_DIR = Path("./data/hard_label")

    TRAIN_PATH = DATA_DIR / "fnn_train.npz"
    VAL_PATH = DATA_DIR / "fnn_val.npz"

    learning_rate = trial.suggest_loguniform("lr", 1e-5, 1e-2)
    weight_decay = trial.suggest_loguniform("weight_decay", 1e-6, 1e-3)

    num_hidden_layers = trial.suggest_int("num_hidden_layers", 2, 4)

    hidden_layers = []
    layer_dropouts = []

    for i in range(num_hidden_layers):
        out_features = trial.suggest_categorical(
            f"hidden_out_features_{i}",
            [128, 256, 512, 1024],
        )
        dropout = trial.suggest_uniform(
            f"hidden_dropout_{i}",
            0.0,
            0.5,
        )

        hidden_layers.append(out_features)
        layer_dropouts.append(dropout)

    activation = trial.suggest_categorical("activation", ["relu", "elu", "gelu"])
    layer_norm = trial.suggest_categorical("layer_norm", [True, False])

    scheduler_params = {
        "mode": "min",
        "factor": 0.9,
        "patience": 10,
        "min_lr": 1e-9,
    }

    cfg = {
        "input_dim": 4295,
        "output_dim": 2030,
        "hidden_layers": hidden_layers,
        "layer_dropouts": layer_dropouts,
        "dropout": 0.0,
        "activation": activation,
        "layer_norm": layer_norm,
        "kwargs_algorithm": {
            "lr": learning_rate,
            "weight_decay": weight_decay,
        },
        "lr_scheduler": {
            "type": "ReduceLROnPlateau",
            "params": scheduler_params,
        },

        # IMPORTANT:
        # SoftFNN returns log_softmax only when cfg["loss"] is nn.KLDivLoss.
        # For hard-label training, we want raw logits + CrossEntropyLoss.
        "loss": "cross_entropy",

        "hard_label": True,
        "batch_size": 256,
        "early_stop_patience": 0,
        "data_already_normalized": True,
    }

    target_model_path = Path(
        f"./saved_models/hard_fnn_norm_optuna_sanity/"
        f"hard_fnn_norm_trial_{trial.number + random.randint(1, 100000)}"
    )

    train_losses, val_losses, val_accs = train_hard_fnn(
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        target_model_path=target_model_path,
        cfg=cfg,
        epochs=10,
    )

    trial.set_user_attr("model_path", str(target_model_path))
    trial.set_user_attr("hidden_layers", hidden_layers)
    trial.set_user_attr("layer_dropouts", layer_dropouts)
    trial.set_user_attr("best_val_acc", max(val_accs) if val_accs else 0.0)

    return min(val_losses)


if __name__ == "__main__":
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=30,
        n_warmup_steps=50,
    )

    db_dir = Path("./saved_models/hard_fnn_norm_optuna_sanity")
    db_dir.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name="hard_fnn_norm_sanity_optimization",
        direction="minimize",
        storage="sqlite:///saved_models/hard_fnn_norm_optuna_sanity/study.db",
        load_if_exists=True,
        pruner=pruner,
    )

    study.optimize(objective, n_trials=1)

    print("Best trial:")
    print(study.best_trial)

    best_model_path = study.best_trial.user_attrs.get("model_path")

    if best_model_path:
        best_model_path = Path(best_model_path)
        target = db_dir / "best_model"

        if target.exists():
            shutil.rmtree(target)

        shutil.copytree(best_model_path, target)
        print(f"Best model copied to: {target}")