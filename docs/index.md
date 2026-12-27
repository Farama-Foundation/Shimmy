---
hide-toc: true
firstpage:
lastpage:
---

```{project-logo} _static/img/shimmy-text-transparent.png
:alt: Shimmy Logo
:class: farama-black-logo-invert
```

```{project-heading}
An API conversion tool for reinforcement learning environments.
```

**Shimmy provides [Gymnasium](https://github.com/farama-Foundation/gymnasium) and [PettingZoo](https://github.com/farama-Foundation/pettingZoo/) bindings for popular external RL environments.**


```{eval-rst}
+------------------------------------------------+---------------------------------------------+
| .. figure:: /_static/img/dm_control.gif        | .. figure:: /_static/img/dm_soccer.gif      |
|   :alt: DM Control                             |   :alt: DM Soccer                           |
|   :height: 180px                               |   :height: 180px                            |
|   :target: environments/dm_control             |   :target: environments/dm_multi            |
|                                                |                                             |
|   **DM Control**: 3D physics-based             |   **DM Control Soccer**: Multi-agent        |
|   robotics simulation.                         |   cooperative soccer game.                  |
+------------------------------------------------+---------------------------------------------+
+------------------------------------------------+---------------------------------------------+
| .. figure:: /_static/img/openai_gym.png        | .. figure:: /_static/img/openspiel.png      |
|    :alt: OpenAI Gym                            |   :alt: OpenSpiel                           |
|    :height: 180px                              |   :height: 180px                            |
|    :target: environments/gym                   |   :target: environments/open_spiel          |
|                                                |                                             |
|    **OpenAI Gym**: Compatibility support for   |   **OpenSpiel**: Collection of 70+ board    |
|    Gym v0.21 and v0.26.                        |   & card game environments.                 |
+------------------------------------------------+---------------------------------------------+
```

<style>
@media (min-width: 550px) {
    figure img{
        max-height: 180px;
    }
}
@media (max-width: 550px) {
    figure img{
        max-height: 100px;
    }
}
</style>


Environments can be interacted with using a simple, high-level API:

```python
import gymnasium as gym
import shimmy  # Register the DM Control environments.

env = gym.make("dm_control/acrobot-swingup_sparse-v0", render_mode="human")

observation, info = env.reset(seed=42)
for _ in range(1000):
   action = env.action_space.sample()  # this is where you would insert your policy
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()
```

```{toctree}
:hidden:
:caption: Introduction

content/getting_started
content/basic_usage
```

```{toctree}
:hidden:
:caption: Environments
environments/dm_control
environments/gym
environments/android_env
```

```{toctree}
:hidden:
:caption: Multi-Agent Environments
environments/dm_multi
environments/open_spiel
```

```{toctree}
:hidden:
:caption: Development

release_notes
GitHub <https://github.com/Farama-Foundation/Shimmy>
Contribute to the Docs <https://github.com/Farama-Foundation/Shimmy/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```
