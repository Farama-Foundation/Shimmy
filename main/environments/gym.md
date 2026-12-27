# OpenAI Gym

## [OpenAI Gym](https://github.com/openai/gym)

[OpenAI Gym](https://github.com/openai/gym) is a widely-used standard API for developing reinforcement learning environments and algorithms. OpenAI stopped maintaining Gym in late 2020, leading to the [Farama Foundation](https://farama.org/)’s creation of [Gymnasium](https://gymnasium.farama.org/) a maintained fork and drop-in replacement for Gym (see [blog post](https://farama.org/Announcing-The-Farama-Foundation)).

Shimmy provides compatibility wrappers to convert Gym [V26](https://github.com/openai/gym/releases/tag/0.26.0) and [V21](https://github.com/openai/gym/releases/tag/v0.21.0) environments to [Gymnasium](https://gymnasium.farama.org/).

![OpenAI Gym](_static/img/openai_gym.png)

## Installation

To install `shimmy` and required dependencies for Gym V26:

```default
pip install shimmy[gym-v26]
```

To install `shimmy` and required dependencies for Gym V21:

```default
pip install shimmy[gym-v21]
```

#### NOTE
For more information about compatibility with Gym, see [https://gymnasium.farama.org/introduction/migration_guide/#compatibility-helpers](https://gymnasium.farama.org/introduction/migration_guide/#compatibility-helpers).

## Usage

Load a Gym V21 environment:

```python
import gymnasium as gym

env = gym.make("GymV21Environment-v0", env_id="CartPole-v1", render_mode="human")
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

## Class Description

### *class* shimmy.openai_gym_compatibility.GymV26CompatibilityV0(env_id: str | None = None, make_kwargs: dict[str, Any] | None = None, env: gym.Env | None = None)

This compatibility layer converts a Gym v26 environment to a Gymnasium environment.

Gym is the original open source Python library for developing and comparing reinforcement learning algorithms
by providing a standard API to communicate between learning algorithms and environments, as well as a
standard set of environments compliant with that API.
Since its release, Gym’s API has become the field standard for doing this.
In 2022, the team that has been maintaining Gym has moved all future development to Gymnasium.

Converts a gym v26 environment to a gymnasium environment.

Either env_id or env must be passed as arguments.

* **Parameters:**
  * **env_id** – The environment id to use in gym.make
  * **make_kwargs** – Additional keyword arguments for make
  * **env** – An gym environment to wrap.

#### reset(seed: int | None = None, options: dict | None = None) → tuple[ObsType, dict]

Resets the environment.

* **Parameters:**
  * **seed** – the seed to reset the environment with
  * **options** – the options to reset the environment with
* **Returns:**
  **(observation, info)**

#### step(action: ActType) → tuple[ObsType, float, bool, bool, dict]

Steps through the environment.

* **Parameters:**
  **action** – action to step through the environment with
* **Returns:**
  **(observation, reward, terminated, truncated, info)**

#### render()

Renders the environment.

* **Returns:**
  **The rendering of the environment, depending on the render mode**

#### close()

Closes the environment.

### *class* shimmy.openai_gym_compatibility.LegacyV21Env(\*args, \*\*kwargs)

A protocol for OpenAI Gym v0.21 environment.

#### observation_space *: gym.Space*

#### action_space *: gym.Space*

#### reset() → Any

Reset the environment and return the initial observation.

#### step(action: Any) → tuple[Any, float, bool, dict]

Run one timestep of the environment’s dynamics.

#### render(mode: str | None = 'human') → Any

Render the environment.

#### close()

Close the environment.

#### seed(seed: int | None = None) → list[int] | None

Set the seed for this env’s random number generator(s).

### *class* shimmy.openai_gym_compatibility.GymV21CompatibilityV0(env_id: str | None = None, make_kwargs: dict | None = None, env: gym.Env | None = None, render_mode: str | None = None)

A wrapper which can transform an environment from the old API to the new API.

Old step API refers to step() method returning (observation, reward, done, info), and reset() only retuning the observation.
New step API refers to step() method returning (observation, reward, terminated, truncated, info) and reset() returning (observation, info).
(Refer to docs for details on the API change)

Known limitations:
- Environments that use self.np_random might not work as expected.

A wrapper which converts old-style envs to valid modern envs.

Some information may be lost in the conversion, so we recommend updating your environment.

#### gym_env *: [LegacyV21Env](#shimmy.openai_gym_compatibility.LegacyV21Env)*

#### reset(seed: int | None = None, options: dict | None = None) → tuple[ObsType, dict]

Resets the environment.

* **Parameters:**
  * **seed** – the seed to reset the environment with
  * **options** – the options to reset the environment with
* **Returns:**
  **(observation, info)**

#### step(action: ActType) → tuple[Any, float, bool, bool, dict]

Steps through the environment.

* **Parameters:**
  **action** – action to step through the environment with
* **Returns:**
  **(observation, reward, terminated, truncated, info)**

#### render() → Any

Renders the environment.

* **Returns:**
  **The rendering of the environment, depending on the render mode**

#### close()

Closes the environment.

### shimmy.openai_gym_compatibility.\_strip_default_wrappers(env: gym.Env) → gym.Env

Adapt legacy Gym’s NumPy references and strip its builtin wrappers.

* **Parameters:**
  **env** – the environment to strip builtin wrappers from
* **Returns:**
  **The environment without builtin wrappers**

### shimmy.openai_gym_compatibility.\_convert_space(space: gym.Space) → gymnasium.Space

Converts a gym space to a gymnasium space.

* **Parameters:**
  **space** – the space to convert
* **Returns:**
  **The converted space**
