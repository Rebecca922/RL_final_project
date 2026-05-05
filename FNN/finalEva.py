#!/usr/bin/env python3
"""
Evaluate a Grid2Op agent with paper-style metrics + timing.

Outputs:
1) raw_episode_results.csv
2) chronic_medians.csv
3) paper_style_summary.csv
4) summary.json
5) timing_per_scenario.csv
6) timing_summary.csv
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import pickle
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_json_file(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _maybe_parse_json_string(text: Optional[str]) -> Dict[str, Any]:
    if text is None or text.strip() == "":
        return {}
    return json.loads(text)


def _merge_dicts(*parts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for part in parts:
        out.update(part)
    return out


def _prepare_agent_kwargs_for_runtime(agent_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert JSON-friendly kwargs into runtime kwargs.

    Important:
    - JSON cannot store a Python scaler object.
    - Put "scaler_path": "./path/to/scaler_all.pkl" in your JSON.
    - This function loads that pickle file and passes it as "scaler" to the agent.
    - It removes "scaler_path" before agent construction because many agent classes
      do not accept a scaler_path argument.

    This works only if the agent actually uses a "scaler" kwarg internally.
    For example, the uploaded GNNAgent supports scaler.
    """
    out = dict(agent_kwargs)

    scaler_path = out.pop("scaler_path", None)

    if scaler_path is not None:
        scaler_path = Path(scaler_path)

        if not scaler_path.exists():
            raise FileNotFoundError(
                f"scaler_path was provided but the file does not exist: {scaler_path}"
            )

        with scaler_path.open("rb") as f:
            out["scaler"] = pickle.load(f)

        print(f"[testEva] Loaded scaler from: {scaler_path}")

    return out


def _quantiles(values: Sequence[float]) -> Tuple[float, float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=0)),
        float(np.median(arr)),
        float(np.quantile(arr, 0.25)),
        float(np.quantile(arr, 0.75)),
    )


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def load_class_from_module_path(module_path: Path, class_name: str):
    module_path = module_path.resolve()
    spec = importlib.util.spec_from_file_location(module_path.stem, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from path: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, class_name):
        available = [name for name in dir(module) if not name.startswith("_")]
        raise AttributeError(
            f"Class '{class_name}' not found in {module_path}. "
            f"Available names include: {available[:20]}"
        )
    return getattr(module, class_name)


def load_class(module_name: Optional[str], module_path: Optional[Path], class_name: str):
    if module_path is not None:
        return load_class_from_module_path(module_path, class_name)
    if module_name is None:
        raise ValueError("You must provide either --agent-module or --agent-module-path.")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def import_grid2op_or_raise():
    try:
        import grid2op
        return grid2op
    except Exception as e:
        raise ImportError(
            "grid2op is required to run this script. "
            "Install it in the same environment where you run evaluation."
        ) from e


def make_env(env_name: str, backend_name: str = "lightsim"):
    grid2op = import_grid2op_or_raise()

    backend = None
    if backend_name.lower() == "lightsim":
        try:
            from lightsim2grid import LightSimBackend
            backend = LightSimBackend()
        except Exception as e:
            raise ImportError(
                "backend='lightsim' requires lightsim2grid. "
                "Install it or switch to --backend pandapower."
            ) from e

    if backend is None:
        return grid2op.make(env_name)
    return grid2op.make(env_name, backend=backend)


def try_make_score_object(env, env_seeds, agent_seeds, nb_scenario: int, max_step: int):
    try:
        from grid2op.utils import ScoreL2RPN2022
    except Exception:
        return None

    return ScoreL2RPN2022(
        env,
        env_seeds=list(env_seeds),
        agent_seeds=list(agent_seeds),
        nb_scenario=int(nb_scenario),
        max_step=int(max_step),
        verbose=0,
    )


def _normalize_agent_kwargs(agent_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in agent_kwargs.items():
        if isinstance(value, str) and (key.endswith("_path") or key.endswith("_file")):
            out[key] = Path(value)
        elif isinstance(value, list) and (key.endswith("_paths") or key.endswith("_files")):
            out[key] = [Path(v) if isinstance(v, str) else v for v in value]
        else:
            out[key] = value
    return out


def instantiate_agent(
    agent_kind: str,
    env,
    agent_module: Optional[str],
    agent_module_path: Optional[Path],
    agent_class: Optional[str],
    agent_kwargs: Dict[str, Any],
):
    if agent_kind == "do_nothing":
        from grid2op.Agent import DoNothingAgent
        return DoNothingAgent(env.action_space)

    if agent_class is None:
        raise ValueError("For custom agents, --agent-class is required.")

    cls = load_class(agent_module, agent_module_path, agent_class)
    agent_kwargs = _normalize_agent_kwargs(agent_kwargs)
    return cls(env.action_space, **agent_kwargs)


@dataclass
class EpisodeRecord:
    master_seed: int
    chronic_local_idx: int
    score: float
    survived_steps: int
    total_steps: int
    chronic_name: str


@dataclass
class TimingRecord:
    master_seed: int
    chronic_local_idx: int
    act_calls: int
    mean_act_ms: float
    median_act_ms: float
    min_act_ms: float
    max_act_ms: float
    total_act_time_s: float
    triggered_calls: int
    mean_triggered_ms: float
    median_triggered_ms: float
    total_simulations: int


@dataclass
class SummaryMetrics:
    score_mean: float
    score_std: float
    score_median: float
    score_q1: float
    score_q3: float
    survival_median: float
    mstcm: float
    n_master_seeds: int
    n_scenarios: int
    n_episode_runs: int


class TimedAgentWrapper:
    """
    Wrap any Grid2Op agent and measure act() runtime.

    This works for:
    - GreedySolverAgent
    - Phase2MARLAgent
    - baseline GNNAgent
    - DoNothingAgent
    """

    def __init__(self, agent):
        grid2op = import_grid2op_or_raise()
        BaseAgent = grid2op.Agent.BaseAgent

        class _TimedAgentWrapper(BaseAgent):
            def __init__(self, wrapped_agent):
                BaseAgent.__init__(self, action_space=wrapped_agent.action_space)
                self.wrapped_agent = wrapped_agent
                self.act_times = []

            def seed(self, seed: int):
                if hasattr(self.wrapped_agent, "seed"):
                    return self.wrapped_agent.seed(seed)
                return None

            def reset(self, obs):
                if hasattr(self.wrapped_agent, "reset"):
                    return self.wrapped_agent.reset(obs)
                return None

            def act(self, observation, reward, done=False):
                start = time.perf_counter()
                action = self.wrapped_agent.act(observation, reward, done)
                elapsed = time.perf_counter() - start
                self.act_times.append(float(elapsed))
                return action

            def get_timing_record(self, master_seed: int, chronic_local_idx: int) -> TimingRecord:
                arr = np.asarray(self.act_times, dtype=float)
                if arr.size == 0:
                    mean_ms = median_ms = min_ms = max_ms = total_s = float("nan")
                else:
                    mean_ms = float(np.mean(arr) * 1000.0)
                    median_ms = float(np.median(arr) * 1000.0)
                    min_ms = float(np.min(arr) * 1000.0)
                    max_ms = float(np.max(arr) * 1000.0)
                    total_s = float(np.sum(arr))

                triggered_times = getattr(self.wrapped_agent, "triggered_times", [])
                triggered_arr = np.asarray(triggered_times, dtype=float)

                if triggered_arr.size == 0:
                    mean_triggered_ms = float("nan")
                    median_triggered_ms = float("nan")
                else:
                    mean_triggered_ms = float(np.mean(triggered_arr) * 1000.0)
                    median_triggered_ms = float(np.median(triggered_arr) * 1000.0)

                triggered_calls = int(getattr(self.wrapped_agent, "num_triggered", 0))
                total_simulations = int(getattr(self.wrapped_agent, "total_simulations", 0))

                return TimingRecord(
                    master_seed=int(master_seed),
                    chronic_local_idx=int(chronic_local_idx),
                    act_calls=int(arr.size),
                    mean_act_ms=mean_ms,
                    median_act_ms=median_ms,
                    min_act_ms=min_ms,
                    max_act_ms=max_ms,
                    total_act_time_s=total_s,
                    triggered_calls=triggered_calls,
                    mean_triggered_ms=mean_triggered_ms,
                    median_triggered_ms=median_triggered_ms,
                    total_simulations=total_simulations,
                )

        self.__class__ = _TimedAgentWrapper
        _TimedAgentWrapper.__init__(self, agent)


class SequenceAgentWrapper:
    """
    ScoreL2RPN2022 expects one agent instance, but it runs many scenarios.
    This wrapper forwards each scenario to one fresh agent.
    """

    def __init__(self, agents: List[Any]):
        if not agents:
            raise ValueError("SequenceAgentWrapper requires at least one agent instance.")

        grid2op = import_grid2op_or_raise()
        BaseAgent = grid2op.Agent.BaseAgent

        class _SequenceAgentWrapper(BaseAgent):
            def __init__(self, wrapped_agents: List[Any]):
                BaseAgent.__init__(self, action_space=wrapped_agents[0].action_space)
                self._agents = wrapped_agents
                self._idx = -1
                self._current = None

            def seed(self, seed: int):
                if self._current is not None and hasattr(self._current, "seed"):
                    return self._current.seed(seed)
                return None

            def reset(self, obs):
                self._idx += 1
                if self._idx >= len(self._agents):
                    raise IndexError(
                        f"SequenceAgentWrapper ran out of agents. "
                        f"Needed more than {len(self._agents)} instances."
                    )
                self._current = self._agents[self._idx]
                if hasattr(self._current, "reset"):
                    return self._current.reset(obs)
                return None

            def act(self, observation, reward, done=False):
                if self._current is None:
                    raise RuntimeError("Agent requested act() before reset().")
                return self._current.act(observation, reward, done)

        self.__class__ = _SequenceAgentWrapper
        _SequenceAgentWrapper.__init__(self, agents)


def build_seed_plan(master_seed: int, n_scenarios: int) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(int(master_seed))
    env_seeds = rng.integers(0, 2**31 - 1, size=n_scenarios, dtype=np.int64).tolist()
    agent_seeds = rng.integers(0, 2**31 - 1, size=n_scenarios, dtype=np.int64).tolist()
    return [int(x) for x in env_seeds], [int(x) for x in agent_seeds]


def evaluate_with_official_score(
    env_name: str,
    backend_name: str,
    agent_kind: str,
    agent_module: Optional[str],
    agent_module_path: Optional[Path],
    agent_class: Optional[str],
    agent_kwargs: Dict[str, Any],
    master_seeds: Sequence[int],
    n_scenarios: int,
    max_step: int,
    output_dir: Path,
) -> Tuple[List[EpisodeRecord], List[TimingRecord]]:

    records: List[EpisodeRecord] = []
    timing_records: List[TimingRecord] = []

    for master_seed in master_seeds:
        env = make_env(env_name, backend_name=backend_name)
        env_seeds, agent_seeds = build_seed_plan(
            master_seed=master_seed,
            n_scenarios=n_scenarios,
        )

        score_obj = try_make_score_object(
            env=env,
            env_seeds=env_seeds,
            agent_seeds=agent_seeds,
            nb_scenario=n_scenarios,
            max_step=max_step,
        )

        if score_obj is None:
            raise RuntimeError(
                "Could not import grid2op.utils.ScoreL2RPN2022. "
                "This script needs it for paper-comparable L2RPN scores."
            )

        timed_agents = []
        for _ in range(n_scenarios):
            base_agent = instantiate_agent(
                agent_kind=agent_kind,
                env=env,
                agent_module=agent_module,
                agent_module_path=agent_module_path,
                agent_class=agent_class,
                agent_kwargs=agent_kwargs,
            )
            timed_agents.append(TimedAgentWrapper(base_agent))

        wrapped_agent = SequenceAgentWrapper(timed_agents)

        seed_dir = _ensure_dir(output_dir / f"master_seed_{master_seed}")
        all_scores, ts_survived, total_ts = score_obj.get(
            wrapped_agent,
            path_save=str(seed_dir),
            nb_process=1,
        )

        chronic_names = [f"chronic_{i:03d}" for i in range(len(all_scores))]

        try:
            if hasattr(env, "chronics_handler") and hasattr(env.chronics_handler, "real_data"):
                rd = env.chronics_handler.real_data
                if hasattr(rd, "subpaths"):
                    subpaths = list(rd.subpaths)
                    if len(subpaths) >= len(all_scores):
                        chronic_names = [Path(p).name for p in subpaths[: len(all_scores)]]
        except Exception:
            pass

        for idx, (score, survived, total, chronic_name) in enumerate(
            zip(all_scores, ts_survived, total_ts, chronic_names)
        ):
            records.append(
                EpisodeRecord(
                    master_seed=int(master_seed),
                    chronic_local_idx=int(idx),
                    score=_safe_float(score),
                    survived_steps=int(survived),
                    total_steps=int(total),
                    chronic_name=str(chronic_name),
                )
            )

        for idx, timed_agent in enumerate(timed_agents):
            timing_records.append(
                timed_agent.get_timing_record(
                    master_seed=int(master_seed),
                    chronic_local_idx=int(idx),
                )
            )

        if hasattr(env, "close"):
            env.close()

    return records, timing_records


def summarize_records(records: Sequence[EpisodeRecord]):
    if not records:
        raise ValueError("No episode records to summarize.")

    df = pd.DataFrame([asdict(r) for r in records])

    score_mean, score_std, score_median, score_q1, score_q3 = _quantiles(df["score"].tolist())
    survival_median = float(np.median(df["survived_steps"].to_numpy(dtype=float)))

    chronic_group = (
        df.groupby(["chronic_local_idx", "chronic_name"], as_index=False)
        .agg(
            median_survival=("survived_steps", "median"),
            median_score=("score", "median"),
            mean_score=("score", "mean"),
            n_runs=("score", "count"),
        )
        .sort_values(["chronic_local_idx", "chronic_name"])
        .reset_index(drop=True)
    )

    mstcm = float(np.median(chronic_group["median_survival"].to_numpy(dtype=float)))

    summary = SummaryMetrics(
        score_mean=score_mean,
        score_std=score_std,
        score_median=score_median,
        score_q1=score_q1,
        score_q3=score_q3,
        survival_median=survival_median,
        mstcm=mstcm,
        n_master_seeds=int(df["master_seed"].nunique()),
        n_scenarios=int(df["chronic_local_idx"].nunique()),
        n_episode_runs=int(len(df)),
    )

    paper_table = pd.DataFrame(
        [
            {
                "score_mean": summary.score_mean,
                "score_std": summary.score_std,
                "score_median": summary.score_median,
                "score_q1": summary.score_q1,
                "score_q3": summary.score_q3,
                "survival_median": summary.survival_median,
                "MSTCM": summary.mstcm,
                "n_master_seeds": summary.n_master_seeds,
                "n_scenarios": summary.n_scenarios,
                "n_episode_runs": summary.n_episode_runs,
            }
        ]
    )

    return summary, chronic_group, paper_table


def summarize_timing(timing_records: Sequence[TimingRecord]) -> pd.DataFrame:
    if not timing_records:
        return pd.DataFrame()

    df = pd.DataFrame([asdict(r) for r in timing_records])

    total_act_calls = int(df["act_calls"].sum())

    weighted_mean_act_ms = float(
        np.average(
            df["mean_act_ms"].fillna(0.0),
            weights=np.maximum(df["act_calls"], 1),
        )
    )

    summary = {
        "total_act_calls": total_act_calls,
        "mean_of_scenario_mean_act_ms": float(df["mean_act_ms"].mean()),
        "median_of_scenario_median_act_ms": float(df["median_act_ms"].median()),
        "min_scenario_act_ms": float(df["min_act_ms"].min()),
        "max_scenario_act_ms": float(df["max_act_ms"].max()),
        "weighted_mean_act_ms": weighted_mean_act_ms,
        "total_act_time_s": float(df["total_act_time_s"].sum()),
        "total_triggered_calls": int(df["triggered_calls"].sum()),
        "mean_triggered_ms": float(df["mean_triggered_ms"].mean(skipna=True)),
        "median_triggered_ms": float(df["median_triggered_ms"].median(skipna=True)),
        "total_simulations": int(df["total_simulations"].sum()),
    }

    return pd.DataFrame([summary])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Grid2Op agent with paper-style metrics and timing."
    )

    parser.add_argument("--env-name", type=str, default="l2rpn_wcci_2022")
    parser.add_argument("--backend", type=str, default="lightsim", choices=["lightsim", "pandapower"])

    parser.add_argument("--agent-kind", type=str, default="custom", choices=["custom", "do_nothing"])
    parser.add_argument("--agent-module", type=str, default=None)
    parser.add_argument("--agent-module-path", type=Path, default=None)
    parser.add_argument("--agent-class", type=str, default=None)
    parser.add_argument("--agent-kwargs-file", type=Path, default=None)
    parser.add_argument("--agent-kwargs-json", type=str, default=None)

    parser.add_argument("--n-master-seeds", type=int, default=20)
    parser.add_argument("--master-seed-start", type=int, default=0)
    parser.add_argument(
        "--master-seed-list",
        type=str,
        default=None,
        help="Optional comma-separated list like '0,1,2,3'.",
    )

    parser.add_argument("--n-scenarios", type=int, default=52)
    parser.add_argument("--max-step", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = _ensure_dir(args.output_dir)

    file_kwargs = _load_json_file(args.agent_kwargs_file)
    inline_kwargs = _maybe_parse_json_string(args.agent_kwargs_json)

    # Keep this JSON-safe version for summary.json.
    agent_kwargs_config = _merge_dicts(file_kwargs, inline_kwargs)

    # Convert JSON-friendly runtime options, e.g. scaler_path -> scaler object.
    agent_kwargs = _prepare_agent_kwargs_for_runtime(agent_kwargs_config)

    if args.master_seed_list:
        master_seeds = [
            int(x.strip())
            for x in args.master_seed_list.split(",")
            if x.strip() != ""
        ]
    else:
        master_seeds = list(
            range(
                int(args.master_seed_start),
                int(args.master_seed_start) + int(args.n_master_seeds),
            )
        )

    records, timing_records = evaluate_with_official_score(
        env_name=args.env_name,
        backend_name=args.backend,
        agent_kind=args.agent_kind,
        agent_module=args.agent_module,
        agent_module_path=args.agent_module_path,
        agent_class=args.agent_class,
        agent_kwargs=agent_kwargs,
        master_seeds=master_seeds,
        n_scenarios=int(args.n_scenarios),
        max_step=int(args.max_step),
        output_dir=output_dir,
    )

    summary, chronic_group, paper_table = summarize_records(records)
    timing_df = pd.DataFrame([asdict(r) for r in timing_records])
    timing_summary = summarize_timing(timing_records)

    raw_df = pd.DataFrame([asdict(r) for r in records])

    raw_df.to_csv(output_dir / "raw_episode_results.csv", index=False)
    chronic_group.to_csv(output_dir / "chronic_medians.csv", index=False)
    paper_table.to_csv(output_dir / "paper_style_summary.csv", index=False)
    timing_df.to_csv(output_dir / "timing_per_scenario.csv", index=False)
    timing_summary.to_csv(output_dir / "timing_summary.csv", index=False)

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": asdict(summary),
                "timing_summary": timing_summary.iloc[0].to_dict() if len(timing_summary) else {},
                "config": {
                    "env_name": args.env_name,
                    "backend": args.backend,
                    "agent_kind": args.agent_kind,
                    "agent_module": args.agent_module,
                    "agent_module_path": str(args.agent_module_path) if args.agent_module_path else None,
                    "agent_class": args.agent_class,
                    "agent_kwargs": agent_kwargs_config,
                    "master_seeds": master_seeds,
                    "n_scenarios": int(args.n_scenarios),
                    "max_step": int(args.max_step),
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )

    print("\n=== Paper-style summary ===")
    print(f"Score mean      : {summary.score_mean:.4f}")
    print(f"Score std       : {summary.score_std:.4f}")
    print(f"Score median    : {summary.score_median:.4f}")
    print(f"Score Q1        : {summary.score_q1:.4f}")
    print(f"Score Q3        : {summary.score_q3:.4f}")
    print(f"Survival median : {summary.survival_median:.1f}")
    print(f"MSTCM           : {summary.mstcm:.1f}")
    print(f"Episode runs    : {summary.n_episode_runs}")

    print("\n=== Timing summary ===")
    if len(timing_summary):
        row = timing_summary.iloc[0]
        print(f"Total act calls              : {int(row['total_act_calls'])}")
        print(f"Mean act time                : {row['mean_of_scenario_mean_act_ms']:.3f} ms")
        print(f"Median act time              : {row['median_of_scenario_median_act_ms']:.3f} ms")
        print(f"Weighted mean act time       : {row['weighted_mean_act_ms']:.3f} ms")
        print(f"Total act time               : {row['total_act_time_s']:.3f} s")
        print(f"Total triggered solver calls : {int(row['total_triggered_calls'])}")
        print(f"Mean triggered time          : {row['mean_triggered_ms']:.3f} ms")
        print(f"Median triggered time        : {row['median_triggered_ms']:.3f} ms")
        print(f"Total simulations            : {int(row['total_simulations'])}")

    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()