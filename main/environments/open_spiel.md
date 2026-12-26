# OpenSpiel

## [DeepMind OpenSpiel](https://github.com/deepmind/open_spiel)

[OpenSpiel](https://github.com/deepmind/open_spiel) is a collection of 70+ environments for common board games, card games, as well as simple grid worlds and social dilemmas.

It supports n-player (single- and multi- agent) zero-sum, cooperative and general-sum, one-shot and sequential, strictly turn-taking and simultaneous-move, perfect and imperfect information games.

Shimmy provides compatibility wrappers to convert all [OpenSpiel](https://github.com/deepmind/open_spiel) environments to [PettingZoo](https://pettingzoo.farama.org/).

![Open Spiel](_static/img/openspiel.png)

Note: [PettingZoo](https://pettingzoo.farama.org/) also provides popular board & card game environments: [PettingZoo Classic](https://pettingzoo.farama.org/environments/classic/).

## Installation

To install `shimmy` and required dependencies:

```default
pip install shimmy[openspiel]
```

We also provide a [Dockerfile](https://github.com/Farama-Foundation/Shimmy/blob/main/bin/openspiel.Dockerfile) for reproducibility and cross-platform compatibility:

```default
curl https://raw.githubusercontent.com/Farama-Foundation/Shimmy/main/bin/openspiel.Dockerfile | docker build -t openspiel -f - . && docker run -it openspiel
```

#### WARNING
OpenSpiel does not currently support Windows operating systems.

## Usage

Load an `openspiel` environment:

```python
import pettingzoo
import shimmy

env = pettingzoo.make("aec", "open_spiel/compatibility-env-v0", game_name="backgammon", render_mode="human")
```

Wrap an existing `openspiel` environment:

```python
import pyspiel
import pettingzoo
import shimmy

env = pyspiel.load_game("2048")
env = pettingzoo.make("aec", "open_spiel/compatibility-env-v0", env=env)
```

Note: using the `env` and `game_name` arguments together will result in a `ValueError`.

* Use `env` to wrap an existing OpenSpiel environment.
* Use `game_name` to load a new OpenSpiel environment.

Run the environment:

```python
env.reset()
for agent in env.agent_iter():
    observation, reward, termination, truncation, info = env.last()
    if termination or truncation:
        action = None
    else:
        action = env.action_space(agent).sample(info["action_mask"])  # this is where you would insert your policy
    env.step(action)
    env.render()
env.close()
```

#### WARNING
OpenSpiel does not support random seeding for all environments.

#### WARNING
OpenSpiel does not support graphical rendering, and only supports ASCII text rendering for some environments. Environments which do not provide rendering will print the internal game state.

## Environment options

Pass these options as keyword arguments to `pettingzoo.make`.
