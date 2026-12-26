[![Python](https://img.shields.io/pypi/pyversions/shimmy.svg)](https://pypi.org/project/shimmy/)
[![PyPI version](https://img.shields.io/pypi/v/shimmy.svg)](https://pypi.org/project/shimmy/)
[![Tests](https://img.shields.io/github/actions/workflow/status/Farama-Foundation/Shimmy/run-tests.yml?branch=main&label=tests)](https://github.com/Farama-Foundation/Shimmy/actions/workflows/run-tests.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
  <a href="https://shimmy.farama.org/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/_static/img/shimmy-text-transparent-white.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/_static/img/shimmy-text-transparent.png">
      <img alt="Shimmy" src="https://raw.githubusercontent.com/Farama-Foundation/Shimmy/main/docs/_static/img/shimmy-text-transparent.png" width="500px">
    </picture>
  </a>
</p>

Shimmy adapts external reinforcement learning environments to the [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) APIs.

[Documentation](https://shimmy.farama.org/) · [PyPI](https://pypi.org/project/shimmy/) · [DOI](https://doi.org/10.5281/zenodo.8140744) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/Farama-Foundation/Shimmy/issues) · [Farama Discord](https://discord.gg/PfR7a79FpQ)

## Supported APIs

### [OpenAI Gym](https://shimmy.farama.org/environments/gym/)
- Bindings to convert [OpenAI Gym](https://github.com/openai/gym) environments to [Gymnasium](https://gymnasium.farama.org/).

### [DeepMind Control](https://shimmy.farama.org/environments/dm_control/)
- Bindings to convert [DM Control](https://github.com/deepmind/dm_control/) environments to [Gymnasium](https://gymnasium.farama.org/).

### [DeepMind Control: Multi-Agent](https://shimmy.farama.org/environments/dm_multi/)
- Bindings to convert [DM Control Soccer](https://github.com/deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md) environments to [PettingZoo](https://pettingzoo.farama.org/).

### [OpenSpiel](https://shimmy.farama.org/environments/open_spiel/)
- Bindings to convert [OpenSpiel](https://github.com/deepmind/open_spiel) environments to [PettingZoo](https://pettingzoo.farama.org/).

## Installation and Usage

To install Shimmy from [PyPI](https://pypi.org/):
```
pip install shimmy
```
To install required dependencies for environments, specify them as follows:
```
pip install "shimmy[dm-control]"
```

Choices: `gym-v21`, `gym-v26`, `dm-control`, `dm-control-multi-agent`, `openspiel`

### Compatibility of optional dependencies

Some extras have stricter Python requirements than Shimmy itself. If an extra is incompatible with your interpreter, install it in a separate virtual environment with a compatible Python release.

- `gym-v21` needs `setuptools==65.5.0` and `pip<24.1` to install Gym 0.21.0. That setuptools release relies on `pkgutil.ImpImporter`.
- `gym-v26` pins `numpy<2.0`. Without a compatible wheel, pip may try to build NumPy from source.
- For `dm-control` and `dm-control-multi-agent`, check wheel availability for `labmaze`. For `openspiel`, check `open_spiel`.

## Basic usage

This is an example of using Shimmy to convert DM Control environments into a Gymnasium-compatible environment:

```python
import gymnasium as gym
from shimmy.registration import DM_CONTROL_SUITE_ENVS

env_ids = [f"dm_control/{'-'.join(item)}-v0" for item in DM_CONTROL_SUITE_ENVS]
print(env_ids)

env = gym.make(env_ids[0])
env_flatten = gym.wrappers.FlattenObservation(env)
print(env_ids[0])
print("===🌎", env.observation_space)
print("===🕹️", env.action_space)
print("---flattened 🌎", env_flatten.observation_space)
print("---flattened 🕹️", env_flatten.action_space)
```
```bash
['dm_control/acrobot-swingup-v0', 'dm_control/acrobot-swingup_sparse-v0', 'dm_control/ball_in_cup-catch-v0', 'dm_control/cartpole-balance-v0', 'dm_control/cartpole-balance_sparse-v0', 'dm_control/cartpole-swingup-v0', 'dm_control/cartpole-swingup_sparse-v0', 'dm_control/cartpole-two_poles-v0', 'dm_control/cartpole-three_poles-v0', 'dm_control/cheetah-run-v0', 'dm_control/dog-stand-v0', 'dm_control/dog-walk-v0', 'dm_control/dog-trot-v0', 'dm_control/dog-run-v0', 'dm_control/dog-fetch-v0', 'dm_control/finger-spin-v0', 'dm_control/finger-turn_easy-v0', 'dm_control/finger-turn_hard-v0', 'dm_control/fish-upright-v0', 'dm_control/fish-swim-v0', 'dm_control/hopper-stand-v0', 'dm_control/hopper-hop-v0', 'dm_control/humanoid-stand-v0', 'dm_control/humanoid-walk-v0', 'dm_control/humanoid-run-v0', 'dm_control/humanoid-run_pure_state-v0', 'dm_control/humanoid_CMU-stand-v0', 'dm_control/humanoid_CMU-run-v0', 'dm_control/lqr-lqr_2_1-v0', 'dm_control/lqr-lqr_6_2-v0', 'dm_control/manipulator-bring_ball-v0', 'dm_control/manipulator-bring_peg-v0', 'dm_control/manipulator-insert_ball-v0', 'dm_control/manipulator-insert_peg-v0', 'dm_control/pendulum-swingup-v0', 'dm_control/point_mass-easy-v0', 'dm_control/point_mass-hard-v0', 'dm_control/quadruped-walk-v0', 'dm_control/quadruped-run-v0', 'dm_control/quadruped-escape-v0', 'dm_control/quadruped-fetch-v0', 'dm_control/reacher-easy-v0', 'dm_control/reacher-hard-v0', 'dm_control/stacker-stack_2-v0', 'dm_control/stacker-stack_4-v0', 'dm_control/swimmer-swimmer6-v0', 'dm_control/swimmer-swimmer15-v0', 'dm_control/walker-stand-v0', 'dm_control/walker-walk-v0', 'dm_control/walker-run-v0']
dm_control/acrobot-swingup-v0
===🌎 Dict('orientations': Box(-inf, inf, (4,), float64), 'velocity': Box(-inf, inf, (2,), float64))
===🕹️ Box(-1.0, 1.0, (1,), float64)
---flattened 🌎 Box(-inf, inf, (6,), float64)
---flattened 🕹️ Box(-1.0, 1.0, (1,), float64)
```

See [Basic Usage](https://shimmy.farama.org/content/basic_usage/) for more information.

### Multi-agent environments

Install the corresponding extra (`shimmy[openspiel]` or `shimmy[dm-control-multi-agent]`).
Import Shimmy to register the installed backends with PettingZoo 1.27 or later.
Use `pettingzoo.make` in place of the compatibility class constructors.

```python
import pettingzoo
import shimmy

game = pettingzoo.make("aec", "open_spiel/compatibility-env-v0", game_name="tic_tac_toe")
soccer = pettingzoo.make("parallel", "dm_control/multi-agent-compatibility-env-v0", team_size=2)
```

To adapt an existing environment, pass `env=...` in place of `game_name` or `team_size`.

## Project Maintainers

Project Manager: [Jin Huang](https://github.com/Trenza1ore)

Maintenance for this project is also contributed by the broader Farama team: [farama.org/team](https://farama.org/team).

## Citation

If you use Shimmy in your research, please cite:
```
@software{jun_jet_tai_2023_8140744,
  author       = {Jun Jet Tai and
                  Mark Towers and
                  Elliot Tower},
  title        = {{Shimmy: Gymnasium and PettingZoo Wrappers for
                   Commonly Used Environments}},
  month        = jun,
  year         = 2023,
  publisher    = {Zenodo},
  version      = {v1.1.0},
  doi          = {10.5281/zenodo.8140744},
  url          = {https://doi.org/10.5281/zenodo.8140744}
}
```
