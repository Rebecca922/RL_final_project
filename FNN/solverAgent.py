import time
from pathlib import Path

import numpy as np
from grid2op.Agent import BaseAgent


class GreedySolverAgent(BaseAgent):
    """
    Stable Greedy90% solver baseline with topology reversion.

    Paper-style logic:
    1. If max rho < activation_threshold:
        check topology reversion.
        Apply reversion only if simulated max rho <= reversion_threshold.
        Otherwise DoNothing.

    2. If max rho >= activation_threshold:
        simulate all candidate topology actions from actions.npy.
        choose the action with the lowest simulated max rho.
    """

    def __init__(
        self,
        action_space,
        action_space_file="./data/actions.npy",
        activation_threshold=0.90,
        reversion_threshold=0.80,
        max_actions=None,
        verbose=False,
        print_every=100,
    ):
        super().__init__(action_space)

        self.action_space_file = Path(action_space_file)
        self.activation_threshold = float(activation_threshold)
        self.reversion_threshold = float(reversion_threshold)
        self.max_actions = max_actions
        self.verbose = bool(verbose)
        self.print_every = int(print_every)

        if not self.action_space_file.exists():
            raise FileNotFoundError(f"Cannot find action file: {self.action_space_file}")

        self.actions = np.load(self.action_space_file, allow_pickle=True)

        if self.actions.ndim != 2:
            raise ValueError(f"Expected actions.npy to be 2D, got shape {self.actions.shape}")

        if self.max_actions is not None:
            self.max_actions = int(self.max_actions)
            self.actions = self.actions[: self.max_actions]

        self.act_times = []
        self.triggered_times = []
        self.reversion_times = []

        self.total_simulations = 0
        self.total_reversion_simulations = 0

        self.num_triggered = 0
        self.num_valid_actions = 0

        self.num_reversion_checks = 0
        self.num_reversion_applied = 0

        print("\nLoaded GreedySolverAgent")
        print(f"Action file: {self.action_space_file}")
        print(f"Number of candidate actions: {len(self.actions)}")
        print(f"Activation threshold: {self.activation_threshold}")
        print(f"Reversion threshold: {self.reversion_threshold}")
        print(f"Print timing every {self.print_every} act calls\n")

    def reset(self, obs):
        pass

    def act(self, observation, reward, done=False):
        start = time.perf_counter()

        try:
            action = self._act_impl(observation)
        except Exception as e:
            if self.verbose:
                print(f"[GreedySolverAgent] Error during act(): {e}")
            action = self.action_space({})

        elapsed = time.perf_counter() - start
        self.act_times.append(elapsed)

        if self.print_every > 0 and len(self.act_times) % self.print_every == 0:
            self._print_timing_summary()

        return action

    def _act_impl(self, observation):
        current_rho = float(np.max(observation.rho))

        # ------------------------------------------------------------
        # Case 1: not emergency.
        # Check topology reversion before DoNothing.
        # ------------------------------------------------------------
        if current_rho < self.activation_threshold:
            revert_action = self._try_topology_reversion(observation, current_rho)

            if revert_action is not None:
                return revert_action

            return self.action_space({})

        # ------------------------------------------------------------
        # Case 2: emergency.
        # Simulate all candidate topology actions.
        # ------------------------------------------------------------
        trigger_start = time.perf_counter()
        self.num_triggered += 1

        best_action_vect = None
        best_rho = float("inf")
        valid_count_this_step = 0

        for action_vect in self.actions:
            try:
                action = self.action_space.from_vect(action_vect)
                sim_obs, sim_reward, sim_done, sim_info = observation.simulate(action)

                self.total_simulations += 1

                if sim_done:
                    continue

                sim_rho = float(np.max(sim_obs.rho))
                valid_count_this_step += 1

                if sim_rho < best_rho:
                    best_rho = sim_rho
                    best_action_vect = action_vect

            except Exception:
                continue

        self.num_valid_actions += valid_count_this_step
        self.triggered_times.append(time.perf_counter() - trigger_start)

        if best_action_vect is None:
            if self.verbose:
                print(f"[GreedySolverAgent] rho={current_rho:.4f}, no valid action found")
            return self.action_space({})

        if self.verbose:
            print(
                f"[GreedySolverAgent] rho before={current_rho:.4f}, "
                f"rho after={best_rho:.4f}, "
                f"valid_actions={valid_count_this_step}"
            )

        return self.action_space.from_vect(best_action_vect)

    def _try_topology_reversion(self, observation, current_rho):
        """
        Try to revert topology back toward reference topology.

        Apply only if simulated max rho <= reversion_threshold.
        """
        reversion_start = time.perf_counter()
        self.num_reversion_checks += 1

        candidates = self._get_reversion_candidate_actions(observation)

        if not candidates:
            return None

        best_action = None
        best_rho = float("inf")

        for action in candidates:
            try:
                sim_obs, sim_reward, sim_done, sim_info = observation.simulate(action)
                self.total_reversion_simulations += 1

                if sim_done:
                    continue

                sim_rho = float(np.max(sim_obs.rho))

                if sim_rho < best_rho:
                    best_rho = sim_rho
                    best_action = action

            except Exception:
                continue

        self.reversion_times.append(time.perf_counter() - reversion_start)

        if best_action is not None and best_rho <= self.reversion_threshold:
            self.num_reversion_applied += 1

            if self.verbose:
                print(
                    f"[GreedySolverAgent] Topology reversion applied: "
                    f"rho before={current_rho:.4f}, "
                    f"rho after={best_rho:.4f}"
                )

            return best_action

        if self.verbose and best_action is not None:
            print(
                f"[GreedySolverAgent] Reversion rejected: "
                f"rho before={current_rho:.4f}, "
                f"best reverted rho={best_rho:.4f}, "
                f"threshold={self.reversion_threshold:.4f}"
            )

        return None

    def _get_reversion_candidate_actions(self, observation):
        """
        Build topology reversion candidate actions.

        This uses Grid2Op's observation.get_back_to_ref_state(action_space).
        Different Grid2Op versions may return different formats, so this
        function handles the common ones.
        """
        candidates = []

        if not hasattr(observation, "get_back_to_ref_state"):
            return candidates

        try:
            back_to_ref = observation.get_back_to_ref_state(self.action_space)
        except Exception:
            return candidates

        if back_to_ref is None:
            return candidates

        # Case 1: already a Grid2Op action
        try:
            if hasattr(back_to_ref, "to_vect"):
                candidates.append(back_to_ref)
                return candidates
        except Exception:
            pass

        # Case 2: dictionary format
        if isinstance(back_to_ref, dict):
            sub_candidates = None

            for key in ["substation", "substations", "subs", "sub"]:
                if key in back_to_ref:
                    sub_candidates = back_to_ref[key]
                    break

            if sub_candidates is None:
                return candidates

            for item in sub_candidates:
                try:
                    sub_id, sub_topo = item

                    action = self.action_space(
                        {
                            "set_bus": {
                                "substations_id": [
                                    (int(sub_id), np.asarray(sub_topo, dtype=int))
                                ]
                            }
                        }
                    )

                    candidates.append(action)

                except Exception:
                    continue

            return candidates

        # Case 3: list format
        if isinstance(back_to_ref, list):
            for item in back_to_ref:
                try:
                    if hasattr(item, "to_vect"):
                        candidates.append(item)
                    else:
                        sub_id, sub_topo = item
                        action = self.action_space(
                            {
                                "set_bus": {
                                    "substations_id": [
                                        (int(sub_id), np.asarray(sub_topo, dtype=int))
                                    ]
                                }
                            }
                        )
                        candidates.append(action)
                except Exception:
                    continue

        return candidates

    def _print_timing_summary(self):
        if not self.act_times:
            return

        avg_all_ms = np.mean(self.act_times) * 1000.0
        med_all_ms = np.median(self.act_times) * 1000.0

        print("\n=== GreedySolverAgent Timing Summary ===")
        print(f"Act calls                    : {len(self.act_times)}")
        print(f"Triggered solver calls       : {self.num_triggered}")
        print(f"Candidate actions            : {len(self.actions)}")
        print(f"Total solver simulations     : {self.total_simulations}")
        print(f"Average act time             : {avg_all_ms:.3f} ms")
        print(f"Median act time              : {med_all_ms:.3f} ms")

        if self.triggered_times:
            avg_trigger_ms = np.mean(self.triggered_times) * 1000.0
            med_trigger_ms = np.median(self.triggered_times) * 1000.0
            avg_valid = self.num_valid_actions / max(1, self.num_triggered)

            print(f"Average triggered time       : {avg_trigger_ms:.3f} ms")
            print(f"Median triggered time        : {med_trigger_ms:.3f} ms")
            print(f"Avg valid actions/trigger    : {avg_valid:.2f}")

        print(f"Reversion checks             : {self.num_reversion_checks}")
        print(f"Reversion applied            : {self.num_reversion_applied}")
        print(f"Reversion simulations        : {self.total_reversion_simulations}")

        if self.reversion_times:
            avg_rev_ms = np.mean(self.reversion_times) * 1000.0
            med_rev_ms = np.median(self.reversion_times) * 1000.0

            print(f"Average reversion time       : {avg_rev_ms:.3f} ms")
            print(f"Median reversion time        : {med_rev_ms:.3f} ms")

        print("===========================================\n")

    def print_timing_summary(self):
        self._print_timing_summary()