"""Grid2Op agent wrapper for a trained SoftFNN model.

This FNN agent is designed for ablation against the GNN agent.

Main idea:
- Keep the same candidate action simulation / threshold / topology logic.
- Replace the GNN encoder with a plain FNN over vector observations.
- During evaluation, align observation dimension with the trained FNN input_dim.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import List, Optional, Union

import grid2op
import numpy as np
import torch
from grid2op.Agent import BaseAgent
from sklearn.base import BaseEstimator

from gnn.fnn_models import SoftFNN
from gnn.obs_converter import obs_to_vect
from evaluation.utilities import (
    find_best_line_to_reconnect,
    is_legal,
    split_action_and_return,
    simulate_action,
    revert_topo,
)


class FNNAgent(BaseAgent):
    def __init__(
        self,
        action_space,
        model_path: Union[Path, str],
        action_space_path: Optional[Union[Path, List[Path]]] = None,
        this_directory_path: Optional[str] = "./",
        subset: Optional[Union[bool, list]] = False,
        scaler: Optional[BaseEstimator] = None,
        best_action_threshold: float = 0.90,
        topo: Optional[bool] = True,
        check_overload: Optional[bool] = False,
        max_action_sim: Optional[int] = 2030,
        action_space_file: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        allow_auto_crop: bool = True,
    ):
        BaseAgent.__init__(self, action_space=action_space)

        if isinstance(action_space_file, (str, Path)):
            action_space_path = Path(action_space_file)

        self.actions = self.__collect_action(this_directory_path, action_space_path)

        self.subset = subset
        self.scaler = scaler
        self.best_action_threshold = best_action_threshold
        self.topo = bool(topo)
        self.check_overload = check_overload
        self.max_action_sim = int(max_action_sim)
        self.next_actions = None
        self.overflow_steps = 0
        self.device = torch.device(device or "cpu")
        self.allow_auto_crop = bool(allow_auto_crop)

        model_path = Path(model_path)

        with open(model_path / "train_config.pkl", "rb") as f:
            train_conf = pickle.load(f)[0]

        self.train_conf = train_conf
        self.expected_input_dim = int(train_conf.get("input_dim"))

        self.model = SoftFNN(train_conf)
        state_dict = torch.load(model_path / "model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

        self.scaler_input_dim = None
        if self.scaler is not None and hasattr(self.scaler, "n_features_in_"):
            self.scaler_input_dim = int(self.scaler.n_features_in_)

        logging.info(f"Loaded SoftFNN model from {model_path}")
        logging.info(f"FNN expected input_dim = {self.expected_input_dim}")
        logging.info(f"Scaler expected input_dim = {self.scaler_input_dim}")

    def __collect_action(
        self,
        this_directory_path: str,
        action_space_path: Union[Path, List[Path]],
    ) -> np.ndarray:
        if action_space_path is None:
            raise ValueError("action_space_path or action_space_file is required")

        if isinstance(action_space_path, (str, Path)):
            action_space_path = Path(action_space_path)

            if action_space_path.is_file():
                return np.load(str(action_space_path))

            if action_space_path.is_dir():
                files = [
                    f
                    for f in os.listdir(action_space_path)
                    if "actions" in f and f.endswith(".npy")
                ]

                if not files:
                    raise FileNotFoundError("No actions*.npy files were found")

                return np.concatenate(
                    [np.load(action_space_path / f) for f in files],
                    axis=0,
                )

        if isinstance(action_space_path, list):
            return np.concatenate([np.load(str(p)) for p in action_space_path], axis=0)

        raise ValueError(f"Invalid action_space_path: {action_space_path}")

    def reset(self, obs: grid2op.Observation.BaseObservation):
        self.next_actions = None

    def act(
        self,
        observation: grid2op.Observation.BaseObservation,
        reward: float,
        done: bool,
    ):
        action, _ = self.act_with_id(observation)
        return action

    def act_with_id(self, observation: grid2op.Observation.BaseObservation):
        if self.next_actions is not None:
            try:
                next_action = next(self.next_actions)
                next_action = find_best_line_to_reconnect(
                    obs=observation,
                    original_action=next_action,
                )

                if is_legal(next_action, observation):
                    return next_action, -1

            except StopIteration:
                self.next_actions = None

        if observation.rho.max() >= 1:
            self.overflow_steps += 1
        else:
            self.overflow_steps = 0

        if observation.rho.max() < self.best_action_threshold:
            if self.topo:
                action_array = revert_topo(
                    self.action_space,
                    observation,
                    rho_limit=0.8,
                )
                default_action = self.action_space.from_vect(action_array)
            else:
                default_action = self.action_space({})

            default_action = find_best_line_to_reconnect(
                obs=observation,
                original_action=default_action,
            )

            return default_action, -1

        min_rho = observation.rho.max()
        idx_chosen = None

        sorted_actions = self.__get_actions(observation)[: self.max_action_sim]

        for idx in sorted_actions:
            action_vect = self.actions[idx, :]

            rho_max, valid_action = simulate_action(
                action_space=self.action_space,
                obs=observation,
                action_vect=action_vect,
                check_overload=self.check_overload,
            )

            if not valid_action:
                continue

            if rho_max <= self.best_action_threshold:
                idx_chosen = idx
                break

            if rho_max < min_rho:
                min_rho = rho_max
                idx_chosen = idx

        if idx_chosen is not None:
            self.next_actions = split_action_and_return(
                observation,
                self.action_space,
                self.actions[idx_chosen, :],
            )
            next_action = next(self.next_actions)
            next_action = find_best_line_to_reconnect(
                obs=observation,
                original_action=next_action,
            )
        else:
            next_action = find_best_line_to_reconnect(
                obs=observation,
                original_action=self.action_space({}),
            )
            idx_chosen = -1

        return next_action, idx_chosen

    def __raw_feature_candidates(
        self,
        obs: grid2op.Observation.BaseObservation,
    ) -> List[np.ndarray]:
        candidates = []

        full_vect = np.asarray(obs.to_vect(), dtype=np.float32).reshape(1, -1)
        candidates.append(full_vect)

        try:
            obs_subset_vect = np.asarray(
                obs_to_vect(obs, False),
                dtype=np.float32,
            ).reshape(1, -1)
            candidates.append(obs_subset_vect)
        except Exception:
            pass

        if isinstance(self.subset, list):
            subset_vect = np.asarray(
                obs.to_vect()[self.subset],
                dtype=np.float32,
            ).reshape(1, -1)
            candidates.insert(0, subset_vect)

        return candidates

    def __select_and_normalize_input(
        self,
        obs: grid2op.Observation.BaseObservation,
    ) -> np.ndarray:
        candidates = self.__raw_feature_candidates(obs)

        if self.scaler is not None and self.scaler_input_dim is not None:
            for raw_x in candidates:
                if raw_x.shape[1] == self.scaler_input_dim:
                    x = self.scaler.transform(raw_x).astype(np.float32)
                    return self.__align_to_model_dim(x)

                if self.allow_auto_crop and raw_x.shape[1] > self.scaler_input_dim:
                    cropped_x = raw_x[:, : self.scaler_input_dim]
                    x = self.scaler.transform(cropped_x).astype(np.float32)
                    return self.__align_to_model_dim(x)

            dims = [c.shape[1] for c in candidates]
            raise ValueError(
                f"Scaler dimension mismatch. "
                f"Scaler expects {self.scaler_input_dim}, "
                f"but available observation feature dims are {dims}. "
                f"Current model expects {self.expected_input_dim}. "
                f"Check scaler_path / subset / feature generation."
            )

        for raw_x in candidates:
            if raw_x.shape[1] == self.expected_input_dim:
                return raw_x.astype(np.float32)

        full_x = candidates[0]
        return self.__align_to_model_dim(full_x)

    def __align_to_model_dim(self, x: np.ndarray) -> np.ndarray:
        current_dim = x.shape[1]
        expected_dim = self.expected_input_dim

        if current_dim == expected_dim:
            return x.astype(np.float32)

        if self.allow_auto_crop and current_dim > expected_dim:
            return x[:, :expected_dim].astype(np.float32)

        raise ValueError(
            f"FNN input dimension mismatch. "
            f"Current input dim = {current_dim}, "
            f"model expected input_dim = {expected_dim}. "
            f"This means training features and eval features are not aligned."
        )

    def __get_actions(self, obs: grid2op.Observation.BaseObservation) -> np.ndarray:
        model_input = self.__select_and_normalize_input(obs)

        x = torch.from_numpy(model_input).float().to(self.device)

        with torch.no_grad():
            scores = self.model(x)
            probs = torch.softmax(scores, dim=1).detach().cpu().numpy().reshape(-1)

        return probs.argsort()[::-1]