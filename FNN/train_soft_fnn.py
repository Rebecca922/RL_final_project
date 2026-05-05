import warnings
from pathlib import Path
import random
import shutil

import optuna
import torch.nn as nn

from gnn.fnn_prediction import train_soft_fnn

warnings.filterwarnings("ignore")


def objective(trial):
    # Dataset paths
    # This npz is already normalized, so training does NOT use scaler.
    TRAIN_PATH = "./data/norm/soft_target_data_fnn_train.npz"
    VAL_PATH = "./data/norm/soft_target_data_fnn_val.npz"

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
        dropout = trial.suggest_uniform(f"hidden_dropout_{i}", 0.0, 0.5)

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
        "loss": nn.KLDivLoss(reduction="batchmean"),
        "hard_label": False,
        "batch_size": 256,
        "early_stop_patience": 0,
        "data_already_normalized": True,
    }

    target_model_path = Path(
        f"./saved_models/fnn_optuna_sanity/"
        f"fnn_trial_{trial.number + random.randint(1, 100000)}"
    )

    loss_report, val_loss_report = train_soft_fnn(
        train_path=Path(TRAIN_PATH),
        val_path=Path(VAL_PATH) if VAL_PATH else None,
        target_model_path=target_model_path,
        scaler=None,
        epochs=600,
        cfg=cfg,
    )

    trial.set_user_attr("model_path", str(target_model_path))
    trial.set_user_attr("hidden_layers", hidden_layers)
    trial.set_user_attr("layer_dropouts", layer_dropouts)

    return min(val_loss_report)


if __name__ == "__main__":
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=30,
        n_warmup_steps=50,
    )

    db_dir = Path("./saved_models/fnn_optuna_sanity")
    db_dir.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name="fnn_sanity_optimization",
        direction="minimize",
        storage="sqlite:///saved_models/fnn_optuna_sanity/study.db",
        load_if_exists=True,
        pruner=pruner,
    )

    study.optimize(objective, n_trials=50)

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