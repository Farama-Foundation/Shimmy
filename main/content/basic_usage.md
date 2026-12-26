# Basic Usage

Shimmy provides API compatibility tools to adapt popular external reinforcement learning environments to work with [Gymnasium](https://github.com/farama-Foundation/gymnasium) and [PettingZoo](https://github.com/farama-Foundation/pettingZoo/).

## Single-agent

Single-agent [Gymnasium](https://gymnasium.farama.org/) environments can be loaded via `gym.make()`:

```python
import gymnasium as gym
env = gym.make("dm_control/acrobot-swingup_sparse-v0")
```

Run the environment:

```python
observation, info = env.reset(seed=42)
for _ in range(1000):
   action = env.action_space.sample()  # this is where you would insert your policy
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()
```

## Multi-agent

Install `shimmy[openspiel]` or `shimmy[dm-control-multi-agent]`. Importing
`shimmy` registers the installed backends with [PettingZoo](https://pettingzoo.farama.org)
1.27 or later. Replace direct compatibility class calls with `pettingzoo.make`.
To wrap an existing game or soccer environment, pass it as `env=`.

### AEC Environments

Load the environment:

```python
import pettingzoo
import shimmy

env = pettingzoo.make("aec", "open_spiel/compatibility-env-v0", game_name="backgammon", render_mode="human")
```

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

### Parallel Environments

Load the environment:

```python
import pettingzoo
import shimmy
from dm_control.locomotion import soccer as dm_soccer

env = dm_soccer.load(team_size=2)
env = pettingzoo.make("parallel", "dm_control/multi-agent-compatibility-env-v0", env=env)
```

Run the environment:

```python
observations, infos = env.reset()
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

### Conversion

Environments loaded as [`ParallelEnv`](https://pettingzoo.farama.org/api/parallel/) can be converted to [`AECEnv`](https://pettingzoo.farama.org/api/aec/) using [`parallel_to_aec`](https://pettingzoo.farama.org/api/wrappers/pz_wrappers/#parallel-to-aec).

Environments loaded as [`AECEnv`](https://pettingzoo.farama.org/api/aec/) can be converted to [`ParallelEnv`](https://pettingzoo.farama.org/api/parallel/) using [`parallel_to_aec`](https://pettingzoo.farama.org/api/wrappers/pz_wrappers/#parallel-to-aec)

* Note: this conversion makes the following assumptions about the underlying environment:
  1. The environment steps in a cycle, i.e. it steps through every live agent in order.
  2. The environment does not update the observations of the agents except at the end of a cycle.

For more information, see [PettingZoo Wrappers](https://pettingzoo.farama.org/api/wrappers/pz_wrappers/).
