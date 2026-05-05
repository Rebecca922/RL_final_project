import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz-path",
        default="./data/exp00-baseline/unnorm/soft_target_data.npz",
    )
    parser.add_argument(
        "--save-path",
        default="./data/exp00-baseline/unnorm/fnn_scaler.pkl",
    )
    parser.add_argument("--num-actions", type=int, default=2030)
    args = parser.parse_args()

    npz_path = Path(args.npz_path)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(npz_path)
    train = data["train"]

    X_train = train[:, :-args.num_actions].astype(np.float32)

    print("X_train shape:", X_train.shape)

    scaler = StandardScaler()
    scaler.fit(X_train)

    with open(save_path, "wb") as f:
        pickle.dump(scaler, f)

    print("Saved scaler to:", save_path)


if __name__ == "__main__":
    main()