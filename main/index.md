**Shimmy provides [Gymnasium](https://github.com/farama-Foundation/gymnasium) and [PettingZoo](https://github.com/farama-Foundation/pettingZoo/) bindings for popular external RL environments.**

| [![DM Control](_static/img/dm_control.gif)](environments/dm_control)   | [![DM Soccer](_static/img/dm_soccer.gif)](environments/dm_multi)   |
|------------------------------------------------------------------------|--------------------------------------------------------------------|
|                                                                        |                                                                    |
| [![OpenAI Gym](_static/img/openai_gym.png)](environments/gym)          | [![OpenSpiel](_static/img/openspiel.png)](environments/open_spiel) |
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
