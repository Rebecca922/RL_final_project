import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

DATA_PATH = "./data/hard_baseline/unnorm/hard_target_data.npz"
SAVE_PATH = "./data/hard_baseline/unnorm/fnn_scaler.pkl"

data = np.load(DATA_PATH)

# 只用 train split
arr = data["train"]

# obs = 前 4295
x = arr[:, :-1]

print("Fitting scaler on shape:", x.shape)

scaler = StandardScaler()
scaler.fit(x)

with open(SAVE_PATH, "wb") as f:
    pickle.dump(scaler, f)

print("Scaler saved to:", SAVE_PATH)