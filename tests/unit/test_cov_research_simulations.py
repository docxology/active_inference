"""Coverage tests for active_inference.research.simulations."""

from datetime import UTC, datetime

import numpy as np
import pytest

from active_inference.research.simulations import (
    ModelConfig,
    ModelRunner,
    SimulationEngine,
)


@pytest.fixture
def engine() -> SimulationEngine:
    return SimulationEngine({"mode": "test"})


class TestModelConfig:
    def test_defaults(self):
        config = ModelConfig(name="m")
        assert config.parameters == {}
        assert config.model_type == "active_inference"
        assert config.time_horizon == 1000
        assert config.time_step == 0.1

    def test_explicit_parameters_kept(self):
        params = {"a": 1}
        assert ModelConfig(name="m", parameters=params).parameters is params


class TestSimulationEngine:
    def test_register_and_list(self, engine):
        assert engine.config == {"mode": "test"}
        assert engine.register_model(ModelConfig(name="a")) is True
        assert engine.register_model(ModelConfig(name="b")) is True
        assert engine.register_model(ModelConfig(name="a")) is False
        assert engine.list_models() == ["a", "b"]

    def test_unknown_model_raises(self, engine):
        with pytest.raises(ValueError, match="Model ghost not found"):
            engine.run_simulation("ghost")

    def test_active_inference_simulation(self, engine):
        engine.register_model(ModelConfig(name="ai", time_horizon=15, time_step=0.5))
        start = datetime.now(UTC)
        results = engine.run_simulation(
            "ai", {"n_states": 3, "n_observations": 4, "n_actions": 2}
        )

        assert results["simulation_id"] == "sim_ai_0"
        assert results["model_name"] == "ai"
        stamp = datetime.fromisoformat(results["timestamp"])
        assert start <= stamp <= datetime.now(UTC)
        assert stamp.tzinfo == UTC
        assert results["time_points"] == pytest.approx(np.linspace(0, 7.5, 15).tolist())
        for key in ("free_energy", "accuracy", "state_beliefs", "actions"):
            assert len(results[key]) == 15
        assert all(0 <= a < 2 for a in results["actions"])
        assert all(0 <= o < 4 for o in results["observations"])
        assert all(sum(b) == pytest.approx(1.0) for b in results["state_beliefs"])
        assert results["accuracy"] == pytest.approx(
            [max(b) for b in results["state_beliefs"]]
        )
        assert (results["n_states"], results["n_observations"]) == (3, 4)
        assert results["n_actions"] == 2

        params = results["model_parameters"]
        assert params["A_shape"] == (4, 3)
        assert params["B_shape"] == (3, 3, 2)
        assert params["C_shape"] == (4,)
        assert params["final_beliefs"] == results["state_beliefs"][-1]
        assert len(params["preferred_observations"]) == 3
        assert set(params["preferred_observations"]) <= set(range(4))

        assert engine.get_simulation_results("sim_ai_0") is results

    def test_active_inference_is_reproducible_with_defaults(self, engine):
        engine.register_model(ModelConfig(name="ai", time_horizon=5))
        first = engine.run_simulation("ai")
        second = engine.run_simulation("ai")
        assert first["simulation_id"] == "sim_ai_0"
        assert second["simulation_id"] == "sim_ai_1"
        assert first["n_states"] == 4
        assert first["free_energy"] == second["free_energy"]
        assert first["actions"] == second["actions"]

    def test_known_model_conditions_and_propagates_selected_action(self, engine):
        # Action 0 stays put, action 1 flips. Observation 1 is preferred.
        params = {
            "A": np.eye(2),
            "B": np.stack([np.eye(2), np.eye(2)[::-1]], axis=2),
            "C": [0.0, 2.0],
            "D": [1.0, 0.0],
        }
        engine.register_model(
            ModelConfig(name="flip", parameters=params, time_horizon=3)
        )
        result = engine.run_simulation("flip")
        assert result["states"] == result["observations"] == [0, 1, 1]
        assert result["actions"] == [1, 0, 0]
        assert result["state_beliefs"] == [[1, 0], [0, 1], [0, 1]]
        assert result["free_energy"] == pytest.approx([0.0] * 3)

    def test_evidence_and_posterior_match_bayes_rule(self, engine):
        likelihood = np.array([[0.9, 0.3], [0.1, 0.7]])
        params = {"A": likelihood, "B": np.eye(2)[:, :, None], "C": [0, 0]}
        engine.register_model(
            ModelConfig(name="bayes", parameters=params, time_horizon=2)
        )
        result = engine.run_simulation("bayes", {"seed": 13})
        prior = np.array([0.5, 0.5])
        for i, obs in enumerate(result["observations"]):
            joint = likelihood[obs] * prior
            assert result["free_energy"][i] == pytest.approx(-np.log(joint.sum()))
            prior = joint / joint.sum()
            assert result["state_beliefs"][i] == pytest.approx(prior)

    @pytest.mark.parametrize(
        "preferences, expected", [([-1e308, 1e308], 1), ([1e308, -1e308], 0)]
    )
    def test_extreme_log_weights_distinguish_mixed_outcomes(
        self, engine, preferences, expected
    ):
        # Both actions can produce either outcome, with opposite probabilities.
        params = {
            "A": np.eye(2),
            "B": [[[0.75, 0.25], [0.75, 0.25]], [[0.25, 0.75], [0.25, 0.75]]],
            "C": preferences,
        }
        engine.register_model(
            ModelConfig(name="mixed", parameters=params, time_horizon=2)
        )
        with np.errstate(over="raise", invalid="raise"):
            result = engine.run_simulation("mixed")
        assert result["actions"] == [expected, expected]

    @pytest.mark.parametrize(
        "size, n_actions, weight, states, actions",
        [
            (2, 2, 1e20, [0, 1, 1], [1, 0, 0]),
            (2, 2, -1e20, [0, 1, 1], [1, 0, 0]),
            (3, 2, 1e20, [0, 1, 2], [1, 1, 0]),
            (3, 3, -1e20, [0, 1, 1], [1, 0, 0]),
        ],
    )
    def test_extreme_preference_only_matters_when_reachable(
        self, engine, size, n_actions, weight, states, actions
    ):
        # Outcome 2 can be impossible, reachable after moving, or reachable
        # immediately. Its penalty must never hide the preference for 1 over 0.
        stay = np.eye(size)
        moves = [np.roll(stay, step, axis=0) for step in range(n_actions)]
        params = {
            "A": np.eye(3, size),
            "B": np.stack(moves, axis=2),
            "C": [0.0, 1.0, weight],
            "D": stay[0],
        }
        engine.register_model(
            ModelConfig(name="ring", parameters=params, time_horizon=3)
        )
        with np.errstate(over="raise", invalid="raise"):
            result = engine.run_simulation("ring")
        assert result["actions"] == actions
        assert result["states"] == result["observations"] == states

    @pytest.mark.parametrize(
        "sensor, predictions, preferences, expected",
        [
            # Only action 1 spreads probability across observable outcomes.
            (np.eye(2), [[1, 0], [0.5, 0.5]], [0, 0], 1),
            # Identical outcome laws, but only action 0 uses the noisy state.
            (
                [[1, 0, 0.5], [0, 1, 0.5]],
                [[0, 0, 1], [0.5, 0.5, 0]],
                [0, 0],
                1,
            ),
            # Half the mass incurs the same extreme penalty for both actions.
            (np.eye(3), [[0.5, 0, 0.5], [0, 0.5, 0.5]], [0, 1, -1e308], 1),
            (np.eye(3), [[0.5, 0, 0.5], [0, 0.5, 0.5]], [1, 1, -1e308], 0),
        ],
        ids=["outcome-entropy", "sensor-ambiguity", "shared-extreme", "exact-tie"],
    )
    def test_one_step_action_objective(
        self, engine, sensor, predictions, preferences, expected
    ):
        # Each action predicts the same distribution from every current state.
        columns = np.array(predictions).T
        params = {
            "A": sensor,
            "B": np.repeat(columns[:, None, :], len(columns), axis=1),
            "C": preferences,
        }
        engine.register_model(
            ModelConfig(name="choice", parameters=params, time_horizon=1)
        )
        with np.errstate(over="raise", invalid="raise"):
            result = engine.run_simulation("choice")
        assert result["actions"] == [expected]
        if preferences == [1, 1, -1e308]:
            # Breaking the tie by one float step gives action 1 a 2**-53 edge.
            adjacent = [1, np.nextafter(1.0, 2.0), -1e308]
            shifted = engine.run_simulation("choice", {"C": adjacent})
            assert shifted["actions"] == [1]

    def test_shared_sensor_penalty_cancels_before_outcome_rounding(self, engine):
        # Either sensor state incurs the penalty with probability 1/4.
        # Only action 1 gives outcome 1 positive probability and gains entropy.
        params = {
            "A": [[0.75, 0], [0, 0.75], [0.25, 0.25]],
            "B": [[[1, 1 - 0.7], [1, 1 - 0.7]], [[0, 0.7], [0, 0.7]]],
            "C": [0, 1, -1e20],
            "D": [1, 0],
        }
        engine.register_model(
            ModelConfig(name="sensor", parameters=params, time_horizon=1)
        )
        result = engine.run_simulation("sensor")
        assert result["state_beliefs"] == [[1, 0]]
        assert result["actions"] == [1]

    def test_shared_transition_penalty_cancels_before_state_rounding(self, engine):
        # States 0 and 1 look alike, so the posterior stays mixed. Every
        # transition puts 1/4 on state 3. Only action 1 can reach state 2.
        transitions = np.zeros((4, 4, 2))
        transitions[0] = 0.75
        transitions[3] = 0.25
        transitions[:, 1, 1] = [0, 0, 0.75, 0.25]
        params = {
            "A": [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "B": transitions,
            "C": [0, 1, -1e20],
            "D": [1 - 0.7, 0.7, 0, 0],
        }
        engine.register_model(
            ModelConfig(name="transition", parameters=params, time_horizon=1)
        )
        result = engine.run_simulation("transition")
        assert result["state_beliefs"] == [params["D"]]
        assert result["actions"] == [1]

        # After observation 0 the posterior odds are 1:5. Both actions now
        # incur the penalty with probability 5/48 and have equal information
        # gain. Action 0 makes outcome 1 more likely by 43/96.
        action0 = [[1, 7 / 8, 0], [0, 0, 0], [0, 1 / 8, 1]]
        action1 = [[0, 0, 0], [3 / 8, 1, 0], [5 / 8, 0, 1]]
        conditioned = {
            "A": [[1 / 8, 5 / 8, 0], [7 / 8, 3 / 8, 0], [0, 0, 1]],
            "B": np.stack([action0, action1], axis=2),
            "seed": 42,
        }
        engine.register_model(
            ModelConfig(name="conditioned", parameters=conditioned, time_horizon=1)
        )
        # The second prior exposes rounding in 0.4 * (5 / 8) even before
        # division. Reverse the preference to require a strict win for action 1.
        for p, rewards, expected in ((0.5, [0, 1], 0), (0.4, [1, 0], 1)):
            for penalty in (0, -1e20):
                inputs = {"D": [p, p, 1 - 2 * p], "C": [*rewards, penalty]}
                trace = engine.run_simulation("conditioned", inputs)
                assert trace["observations"] == [0]
                assert trace["state_beliefs"][0] == pytest.approx([1 / 6, 5 / 6, 0])
                assert trace["actions"] == [expected]

    def test_local_rng_replays_without_changing_global_state(self, engine):
        engine.register_model(ModelConfig(name="seeded", time_horizon=6))
        before = np.random.get_state()
        first = engine.run_simulation("seeded", {"seed": 9})
        replay = engine.run_simulation("seeded", {"seed": 9})
        after = np.random.get_state()
        assert before[0] == after[0] and before[2:] == after[2:]
        np.testing.assert_array_equal(before[1], after[1])
        assert first["observations"] == replay["observations"]
        assert first["states"] == replay["states"]
        assert first["model_parameters"]["seed"] == 9
        assert first["states"][0] == np.random.default_rng(9).choice(4, p=[0.25] * 4)

    @pytest.mark.parametrize(
        "params",
        [
            {"n_actions": 0},
            {"n_states": 2.5},
            {"A": [[1]]},
            {"A": [1], "B": [[[1]]], "C": [0]},
            {"A": [[1]], "B": [[1]], "C": [0]},
            {"A": [[1]], "B": [[[1]]], "C": [float("nan")]},
            {"A": [[1]], "B": [[[1]]], "C": [0], "n_states": 2},
            {"A": [[1]], "B": [[[0.5]]], "C": [0]},
            {"A": [[1.1], [-0.1]], "B": [[[1]]], "C": [0, 0]},
            {"D": [0.3, 0.7]},
        ],
    )
    def test_invalid_model_does_not_publish_results(self, engine, params):
        engine.register_model(
            ModelConfig(name="bad", parameters=params, time_horizon=2)
        )
        with pytest.raises(ValueError):
            engine.run_simulation("bad")
        assert not engine.running_simulations

    def test_unsupported_model_does_not_return_an_oscillator(self, engine):
        engine.register_model(ModelConfig(name="other", model_type="unavailable"))
        with pytest.raises(NotImplementedError, match="unavailable"):
            engine.run_simulation("other")
        assert not engine.running_simulations

    def test_generic_model_signal(self, engine):
        engine.register_model(
            ModelConfig(
                name="wave",
                model_type="oscillator",
                parameters={"amplitude": 2.0, "frequency": 1.0},
                time_horizon=4,
                time_step=1.0,
            )
        )
        results = engine.run_simulation("wave")
        t = np.linspace(0, 4.0, 4)
        expected = 2.0 * np.sin(2 * np.pi * t / 4)
        assert results["signal"] == pytest.approx(expected.tolist())
        assert results["parameters"] == {"amplitude": 2.0, "frequency": 1.0}
        assert "free_energy" not in results

    def test_generic_model_default_parameters(self, engine):
        engine.register_model(
            ModelConfig(name="g", model_type="generic", time_horizon=3, time_step=1.0)
        )
        results = engine.run_simulation("g")
        expected = np.sin(2 * np.pi * np.linspace(0, 3.0, 3) / 3)
        assert results["signal"] == pytest.approx(expected.tolist())

    def test_missing_results(self, engine):
        assert engine.get_simulation_results("sim_none") is None


class TestModelRunner:
    def test_comparison_study(self, engine):
        runner = ModelRunner(engine)
        assert runner.engine is engine
        configs = [
            ModelConfig(name="ai", time_horizon=4),
            ModelConfig(name="gen", model_type="generic", time_horizon=4),
        ]
        # Pre-register one to confirm re-registration is tolerated
        engine.register_model(configs[0])

        study = runner.run_comparison_study(configs, {"n_states": 2})

        assert study["study_id"] == "comparison_2"
        assert [m["config"].name for m in study["models"]] == ["ai", "gen"]
        assert study["models"][0]["results"]["n_states"] == 2
        assert "signal" in study["models"][1]["results"]
        assert study["comparison_metrics"] == {
            "n_models": 2,
            "model_names": ["ai", "gen"],
        }
        assert sorted(engine.running_simulations) == ["sim_ai_0", "sim_gen_1"]

    def test_empty_comparison_study(self, engine):
        study = ModelRunner(engine).run_comparison_study([])
        assert study["models"] == []
        assert study["comparison_metrics"] == {"n_models": 0, "model_names": []}
