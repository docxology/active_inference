"""
Research Framework - Simulation Engine

Multi-scale modeling and simulation capabilities for Active Inference research.
Provides computational models, simulation runners, and analysis tools for
studying complex adaptive systems.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.special import xlogy

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for simulation models"""

    name: str
    model_type: str = "active_inference"
    parameters: Dict[str, Any] = field(default_factory=dict)
    time_horizon: int = 1000
    time_step: float = 0.1

    def __post_init__(self) -> None:
        if not self.parameters:
            self.parameters = {}


def _categorical_model(
    params: Dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the cyclic model or validate supplied A, B, C and optional prior D."""
    if {"A", "B", "C"}.intersection(params):
        if not {"A", "B", "C"}.issubset(params):
            raise ValueError("Supply A, B and C together")
        A = np.asarray(params["A"], dtype=float)
        B = np.asarray(params["B"], dtype=float)
        C = np.asarray(params["C"], dtype=float)
        if A.ndim != 2 or B.ndim != 3:
            raise ValueError("A must be a matrix and B a three-dimensional array")
        n_obs, n_states = A.shape
        n_actions = B.shape[2]
        if (
            min(n_states, n_obs, n_actions) < 1
            or B.shape[:2] != (n_states, n_states)
            or C.shape != (n_obs,)
            or not np.isfinite(C).all()
        ):
            raise ValueError("Inconsistent dimensions or nonfinite log preferences")
        for key, size in (
            ("n_states", n_states),
            ("n_observations", n_obs),
            ("n_actions", n_actions),
        ):
            if params.get(key, size) != size:
                raise ValueError(f"{key} disagrees with supplied matrices")
    else:
        n_states = params.get("n_states", 4)
        n_obs = params.get("n_observations", 8)
        n_actions = params.get("n_actions", 4)
        for size in (n_states, n_obs, n_actions):
            if not isinstance(size, (int, np.integer)) or size < 1:
                raise ValueError(
                    "State, observation and action counts must be positive"
                )
        # Action a moves a positions around a ring. A noisy sensor reports
        # the state modulo the alphabet size, with 20% uniform noise.
        states = np.arange(n_states)
        A = np.full((n_obs, n_states), 0.2 / n_obs)
        A[states % n_obs, states] += 0.8
        B = np.zeros((n_states, n_states, n_actions))
        for action in range(n_actions):
            B[(states + action) % n_states, states, action] = 1.0
        C = np.zeros(n_obs)
        C[0] = np.log(2.0)

    D = np.asarray(params.get("D", np.full(n_states, 1 / n_states)), dtype=float)
    if D.shape != (n_states,):
        raise ValueError("D must have one prior probability per state")
    for name, distribution in (("A", A), ("B", B), ("D", D)):
        if (
            not np.isfinite(distribution).all()
            or (distribution < 0).any()
            or not np.allclose(distribution.sum(axis=0), 1, atol=1e-12, rtol=1e-12)
        ):
            raise ValueError(f"{name} must contain normalized probability columns")
    return A, B, C, D


def _weights(
    probabilities: np.ndarray, *, likelihood: Optional[np.ndarray] = None
) -> tuple[tuple[int, Fraction], ...]:
    """Normalize a distribution, optionally conditioning on an observed outcome."""
    entries: list[tuple[int, Fraction]] = []
    for i in np.flatnonzero(probabilities):
        p = Fraction(float(probabilities[i]))
        if likelihood is not None:
            p *= Fraction(float(likelihood[i]))
        if p:
            entries.append((int(i), p))
    mass = sum((p for _, p in entries), Fraction())
    return tuple((i, p / mass) for i, p in entries)


def _expectation(
    weights: tuple[tuple[int, Fraction], ...], values: tuple[Fraction, ...]
) -> Fraction:
    """Average a state or outcome cost using normalized sparse weights."""
    return sum((p * values[i] for i, p in weights), Fraction())


class SimulationEngine:
    """Core simulation engine for Active Inference models"""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.models: Dict[str, ModelConfig] = {}
        self.running_simulations: Dict[str, Any] = {}

        logger.info("SimulationEngine initialized")

    def register_model(self, config: ModelConfig) -> bool:
        """Register a new simulation model"""
        if config.name in self.models:
            logger.warning(f"Model {config.name} already registered")
            return False

        self.models[config.name] = config
        logger.info(f"Registered model: {config.name}")
        return True

    def run_simulation(
        self, model_name: str, inputs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run a registered model and store its UTC-stamped trace.

        For active inference, inputs override the registered parameters.
        Supply categorical likelihood A, controlled transitions B, log
        preferences C and optional prior D, or counts for the cyclic model.
        The local generator uses seed 42 by default. The accuracy field
        records posterior confidence. Unknown model types are unsupported.
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")

        config = self.models[model_name]
        logger.info(f"Running simulation: {model_name}")

        simulation_id = f"sim_{model_name}_{len(self.running_simulations)}"
        time_points = np.linspace(
            0, config.time_horizon * config.time_step, config.time_horizon
        )

        if config.model_type == "active_inference":
            results = self._simulate_active_inference(time_points, config, inputs or {})
        elif config.model_type in ("oscillator", "generic"):
            results = self._simulate_generic_model(time_points, config, inputs or {})
        else:
            raise NotImplementedError(f"Unsupported model type: {config.model_type}")

        results["simulation_id"] = simulation_id
        results["model_name"] = model_name
        results["timestamp"] = datetime.now(UTC).isoformat()
        self.running_simulations[simulation_id] = results
        logger.info(f"Simulation {simulation_id} completed")
        return results

    def _simulate_active_inference(
        self, time_points: np.ndarray, config: ModelConfig, inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Filter a controlled categorical process and minimize one-step risk."""
        params = {**config.parameters, **inputs}
        A, B, C, prior = _categorical_model(params)
        n_observations, n_states = A.shape
        n_actions = B.shape[2]
        seed = params.get("seed", 42)
        rng = np.random.default_rng(seed)
        state = int(rng.choice(n_states, p=prior))

        # Sensor ambiguity and negative log preference are linear in the
        # next-state probabilities. Average them through A and B once, before
        # either floating-point prediction can perturb a shared penalty.
        log_weights = tuple(Fraction(float(c)) for c in C)
        state_cost = tuple(
            Fraction(float(h)) - _expectation(_weights(A[:, j]), log_weights)
            for j, h in enumerate(-xlogy(A, A).sum(axis=0))
        )
        action_costs = [
            tuple(
                _expectation(_weights(B[:, j, i]), state_cost) for j in range(n_states)
            )
            for i in range(n_actions)
        ]

        states = []
        observations = []
        actions = []
        posteriors = []
        free_energy = []
        confidence = []

        for _ in time_points:
            states.append(state)
            observation = int(rng.choice(n_observations, p=A[:, state]))
            observations.append(observation)

            joint = A[observation] * prior
            evidence = joint.sum()
            posterior = joint / evidence
            posteriors.append(posterior.tolist())
            confidence.append(float(posterior.max()))
            # At the exact posterior, variational free energy equals surprise.
            free_energy.append(float(-np.log(evidence)))

            # Each column predicts a different action. Expected free energy
            # is outcome KL divergence to preferences plus expected ambiguity.
            predicted = np.einsum("ija,j->ia", B, posterior)
            outcomes = A @ predicted
            negative_entropy = xlogy(outcomes, outcomes).sum(axis=0)

            # The log normalizer is common to all actions. For the linear
            # cost, rounding either the joint or the posterior can turn a
            # shared penalty into a spurious preference.
            weights = _weights(prior, likelihood=A[observation])
            scores = [
                Fraction(float(neg_h)) + _expectation(weights, action_costs[i])
                for i, neg_h in enumerate(negative_entropy)
            ]
            action = min(range(n_actions), key=scores.__getitem__)
            actions.append(action)
            prior = predicted[:, action]
            state = int(rng.choice(n_states, p=B[:, state, action]))

        return {
            "time_points": time_points.tolist(),
            "free_energy": free_energy,
            "accuracy": confidence,
            "state_beliefs": posteriors,
            "states": states,
            "actions": actions,
            "observations": observations,
            "n_states": n_states,
            "n_observations": n_observations,
            "n_actions": n_actions,
            "model_parameters": {
                "model": "explicit" if "A" in params else "cyclic",
                "seed": seed,
                "A_shape": A.shape,
                "B_shape": B.shape,
                "C_shape": C.shape,
                "final_beliefs": posteriors[-1] if posteriors else prior.tolist(),
                "preferred_observations": np.argsort(C)[-3:].tolist(),
            },
        }

    def _simulate_generic_model(
        self, time_points: np.ndarray, config: ModelConfig, inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generic model simulation"""
        # Simple generic simulation
        amplitude = config.parameters.get("amplitude", 1.0)
        frequency = config.parameters.get("frequency", 1.0)

        signal = amplitude * np.sin(
            2 * np.pi * frequency * time_points / len(time_points)
        )

        return {
            "time_points": time_points.tolist(),
            "signal": signal.tolist(),
            "parameters": config.parameters,
        }

    def get_simulation_results(self, simulation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve simulation results"""
        return self.running_simulations.get(simulation_id)

    def list_models(self) -> List[str]:
        """List all registered models"""
        return list(self.models.keys())


class ModelRunner:
    """High-level interface for running multiple models"""

    def __init__(self, simulation_engine: SimulationEngine) -> None:
        self.engine = simulation_engine

    def run_comparison_study(
        self, model_configs: List[ModelConfig], inputs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run comparative study across multiple models"""
        logger.info(f"Starting comparison study with {len(model_configs)} models")

        results: Dict[str, Any] = {
            "study_id": f"comparison_{len(model_configs)}",
            "models": [],
            "comparison_metrics": {},
        }

        for config in model_configs:
            # Register model if not already registered
            self.engine.register_model(config)

            # Run simulation
            sim_results = self.engine.run_simulation(config.name, inputs)

            results["models"].append({"config": config, "results": sim_results})

        # Generate comparison metrics
        results["comparison_metrics"] = self._compute_comparison_metrics(
            results["models"]
        )

        logger.info("Comparison study completed")
        return results

    def _compute_comparison_metrics(self, model_results: List[Dict]) -> Dict[str, Any]:
        """Compute comparison metrics across models"""
        metrics = {
            "n_models": len(model_results),
            "model_names": [m["config"].name for m in model_results],
        }

        # Add more sophisticated comparison metrics here
        return metrics
