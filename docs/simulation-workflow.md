# Finite simulation

Use `SimulationEngine` and `ModelConfig` from
`active_inference.research.simulations` in your source checkout. Register a
named model, then call `run_simulation` with the desired state, observation,
and action counts.

```python
from active_inference.research.simulations import ModelConfig, SimulationEngine

engine = SimulationEngine({})
engine.register_model(ModelConfig(name="finite", time_horizon=8, time_step=0.5))
trace = engine.run_simulation(
    "finite", {"n_states": 3, "n_observations": 4, "n_actions": 2, "seed": 42}
)
assert len(trace["state_beliefs"]) == 8
```

With only counts, the hidden states form a ring. Action `a` advances the
state by `a` places. With probability 0.8 the sensor reports the state modulo
the observation count. Otherwise it draws a uniform observation. Outcome
zero has twice the preference weight of each other outcome. The initial
state has a uniform prior. The run uses a local NumPy generator with seed
42 by default and leaves the process-wide random stream alone.

To supply your own categorical model, set `ModelConfig.parameters` or pass
overrides in `inputs`. Supply all three arrays together.

- `A[observation, state]` is the sensor likelihood.
- `B[next_state, state, action]` is the transition probability.
- `C[observation]` gives finite log preference weights.

The engine infers the counts from the arrays. Optional `D[state]` sets the
initial prior for either model. Each probability column of `A` and `B`, and
the vector `D`, must be nonnegative and sum to one.

At each step the engine samples an observation conditional on the hidden
state, applies Bayes' rule, then chooses the action that minimizes the sum
of outcome divergence from preferences and expected sensor entropy.
The selected action advances both the hidden state and the predicted belief.

For action selection, the engine first averages log preferences over each
sensor column. It subtracts that average from the state's sensor entropy,
then averages those costs over each transition column. At each step it
weights the precomputed costs by the posterior and subtracts the entropy
of the predicted observations. The log normalizer is common to all actions.

For these averages the engine treats the stored numbers as exact fractions.
It normalizes each sensor and transition column by its exact sum. To weight
the costs at the current step, it multiplies the stored likelihood of the
observed outcome by the current prior for each state, then normalizes those
products. This avoids rounding the products or the posterior before applying
a large penalty.

A penalty cancels if its probability is the same for every action after
normalization. Equal entries in two sensor columns can give different
probabilities if the stored columns have different exact sums, even when
both sums round to one. An extreme penalty can amplify that difference.

The reported beliefs, predicted priors and entropy calculations still use
floating point. Rounding in the input model, earlier predictions or entropy
terms can affect the choice. An exact score tie favors the lowest action index.

Read `states` as simulated hidden states and `state_beliefs` as posteriors.
The `accuracy` field is the largest posterior component, a confidence measure.
At this exact posterior, `free_energy` equals the negative natural logarithm
of the predictive probability of the observed outcome. Compare the numerical
arrays to verify replay. The UTC timestamp and simulation ID identify a run.

The [offline example](QUICK_START.md) records the configuration, observations,
actions, posterior trajectories and repeat checks in `teaching_fixture.json`.
