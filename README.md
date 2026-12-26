# AI Rocket Landing

## Project summary

AI Rocket Landing is a small reinforcement-learning project built around a
custom [Gymnasium](https://gymnasium.farama.org/) environment. A simulated
rocket starts at a randomized position above a landing pad and must use its
engines to descend, control its horizontal drift, and reach the pad at a safe
speed. A [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO
(Proximal Policy Optimization) agent can be trained to solve the task. The
project also includes a hand-written controller for comparison and a
Streamlit interface for running episodes interactively.

This is a simple 2D-style learning simulation, not a high-fidelity aerospace
physics model. It is intended for experimenting with reinforcement learning,
control behavior, training, and evaluation.

## Simulation

The environment is implemented in `environment/rocket.py` as
`RocketLandingEnv`, following the Gymnasium reset/step API. Each episode begins
with the rocket at a random horizontal position between 40 and 60 and an
altitude between 30 and 80. The landing pad is centered at horizontal position
50 and is 10 units wide.

The agent observes five values: horizontal position, altitude, horizontal
velocity, vertical velocity, and angle. The current simulation keeps the angle
at zero. It has four discrete actions:

| Action | Effect |
| --- | --- |
| 0 | Coast |
| 1 | Fire the main engine, increasing upward velocity |
| 2 | Apply leftward horizontal thrust |
| 3 | Apply rightward horizontal thrust |

Gravity acts on every step. A landing is considered safe when the rocket
touches down within the pad and both horizontal and vertical speeds are below
0.5 units per step. Episodes can also end by exceeding the altitude or
horizontal boundaries, or by reaching the 1,000-step time limit. The reward
encourages approaching the pad while controlling position and velocity, gives
a large bonus for a safe landing, and penalizes crashes and timeouts.

## Training and evaluation

`train.py` creates a PPO model with an MLP policy and trains it for 1,000,000
timesteps. It saves the model to `models/rocket_ppo.zip` and records training
episode statistics in `results/training.monitor.csv` and
`results/rewards.csv`. Training can take a while; running it again trains a
new model and overwrites the saved model and training results.

`controller.py` contains a rule-based `RocketController`. Run
`evaluate.py` to test that controller over 20 deterministic episode seeds and
print its landing results and success rate. This terminal evaluation uses the
manual controller; it does not evaluate the trained PPO model.

`app.py` provides a Streamlit interface. Choose between the saved PPO model
and a manual controller, set the number of episodes, and run an evaluation.
The interface displays each episode's result and reward along with the overall
safe-landing success rate.

## Setup

Use Python 3.10 or later. Install the project dependencies and Streamlit
(required by the interface):

```bash
python -m pip install -r requirement.txt streamlit
```

The repository includes a trained model at `models/rocket_ppo.zip`, so the
interface can evaluate it without retraining. Launch the interface with:

```bash
streamlit run app.py
```

To train a new model:

```bash
python train.py
```

To evaluate the manual controller from the terminal:

```bash
python evaluate.py
```

Run the test suite with:

```bash
python -m pytest
```

## Project files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface for evaluating the PPO model or manual controller |
| `environment/rocket.py` | Gymnasium landing environment and simulation rules |
| `controller.py` | Rule-based manual controller |
| `train.py` | PPO training and training-result export |
| `evaluate.py` | Terminal evaluation of the manual controller |
| `models/rocket_ppo.zip` | Saved PPO model used by the interface |
| `results/` | Training monitor data and episode rewards |
| `test_environment.py` | Tests for environment behavior |
| `test_controller.py` | Tests for manual-controller landing performance |