# Release Notes

## Shimmy 2.1.0

*Released on 2026-12-01 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.1.0) - [PyPI](https://pypi.org/project/shimmy/2.1.0/)*

### Shimmy 2.1.0 Release Notes:

This release adds support for DeepMind AndroidEnv, fixes compatibility issues with Gym and dm-control, and updates the documentation. Python 3.11 or newer is now required, and support for BSuite, DmLab and Melting Pot has been removed.

#### Breaking Changes

* Drop Python 3.10 support ([#164](https://github.com/Farama-Foundation/Shimmy/pull/164)).
* Remove BSuite, DmLab and Melting Pot wrappers because these projects are unmaintained and upstream issues prevent reliable support ([#142](https://github.com/Farama-Foundation/Shimmy/pull/142)).

#### New Features and Improvements

* Add `AndroidEnvCompatibilityV0` for DeepMind AndroidEnv. Install with `pip install "shimmy[android-env]"` ([#143](https://github.com/Farama-Foundation/Shimmy/pull/143)).

#### Bug Fixes

* Fix Gym v21 seeding, preserve `Discrete` space start offsets, and handle `Graph` spaces without edges ([#152](https://github.com/Farama-Foundation/Shimmy/pull/152), [#150](https://github.com/Farama-Foundation/Shimmy/pull/150), [#158](https://github.com/Farama-Foundation/Shimmy/pull/158)).
* Preserve dm_env discrete specification dtypes on Gymnasium 1.3.0 or newer and correctly handle scalar rewards stored in arrays or sequences ([#157](https://github.com/Farama-Foundation/Shimmy/pull/157), [#162](https://github.com/Farama-Foundation/Shimmy/pull/162)).
* Match dm-control multi-agent actions by agent name, and correctly report soccer time limits as truncations and goals as terminations ([#166](https://github.com/Farama-Foundation/Shimmy/pull/166), [#168](https://github.com/Farama-Foundation/Shimmy/pull/168)).

### New Contributors

* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/148](https://github.com/Farama-Foundation/Shimmy/pull/148)
* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/149](https://github.com/Farama-Foundation/Shimmy/pull/149)
* @teddytennant made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/150](https://github.com/Farama-Foundation/Shimmy/pull/150)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/155](https://github.com/Farama-Foundation/Shimmy/pull/155)
* @DenisDrobyshev made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/157](https://github.com/Farama-Foundation/Shimmy/pull/157)
* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/164](https://github.com/Farama-Foundation/Shimmy/pull/164)
* @mottopanikeiku made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/166](https://github.com/Farama-Foundation/Shimmy/pull/166)
* @salma2vec made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/168](https://github.com/Farama-Foundation/Shimmy/pull/168)

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v2.0.1…v2.1.0](https://github.com/Farama-Foundation/Shimmy/compare/v2.0.1...v2.1.0)

## Shimmy 2.0.1

*Released on 2026-04-10 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.0.1) - [PyPI](https://pypi.org/project/shimmy/2.0.1/)*

The last Shimmy release was nearly 18 months ago, this release primarily add explicit support python 3.10 to 3.14 versions.

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v2.0.0…v2.0.1](https://github.com/Farama-Foundation/Shimmy/compare/v2.0.0...v2.0.1)

## Shimmy 2.0.0

*Released on 2024-05-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.0.0) - [PyPI](https://pypi.org/project/shimmy/2.0.0/)*

This release updates Shimmy to support Gymnasium `>= 1.0.0a1`. Most importantly, this affects how environments are registered using Shimmy and Atari is now removed (don’t worry, [ale-py](https://github.com/Farama-Foundation/Arcade-Learning-Environment) now natively supports Gymnasium so there is just no need for Shimmy to do this anymore).

In Gymnasium `< 1.0`, python modules could configure themselves to be loaded on `import gymnasium` removing the need for `import shimmy`, however, behind the scenes, this caused significant issues. Therefore, the development team took the decision to remove this feature from Gymnasium `v1.0`. Moving forward, using Shimmy, users must `import shimmy` for environments to be registered to then be created. For example,

```default
import gymnasium as gym
import shimmy  # this is now necessary

gym.register_envs(shimmy)  # unnecessary but prevents IDEs from complaining

env = gym.make("dm_control/swingup-v0", render_mode="human")

obs, info = env.reset()
episode_over = False
while not episode_over:
	action = policy(obs)  # replace with actual policy
	obs, reward, terminated, truncated, info = env.step(action)
	episode_over = terminated or truncated
env.close()
```

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.3.0…v2.0.0](https://github.com/Farama-Foundation/Shimmy/compare/v1.3.0...v2.0.0)

## Shimmy 1.3.0

*Released on 2023-10-17 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.3.0) - [PyPI](https://pypi.org/project/shimmy/1.3.0/)*

### Shimmy 1.3.0 Release Notes:

This release updates Shimmy’s Melting Pot wrapper to use Melting Pot’s [pypi release](https://pypi.org/project/dm-meltingpot/), and includes a minor rendering bugfix for dm_control,

* Note: Melting Pot requires python version >= 3.10, please upgrade your python installation if you intend to use this wrapper

#### Breaking Changes

* `install_melting_pot.sh` has been removed, as it is no longer necessary for installation because we are using Melting Pot’s pypi release
  * To install all required dependencies, simply run `pip install shimmy[meltingpot]`

#### New Features and Improvements

* Update Melting Pot wrapper to use pypi release ([https://github.com/Farama-Foundation/Shimmy/pull/111](https://github.com/Farama-Foundation/Shimmy/pull/111))

#### Bug Fixes

* Fix dm_control rendering bug when human mode is used by ([https://github.com/Farama-Foundation/Shimmy/pull/104](https://github.com/Farama-Foundation/Shimmy/pull/104))

#### Contributors

@elliottower, @pseudo-rnd-thoughts, @spiglerg @KaleabTessera

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.2.1…v1.3.0](https://github.com/Farama-Foundation/Shimmy/compare/v1.2.1...v1.3.0)

## Shimmy 1.2.1

*Released on 2023-07-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.2.1) - [PyPI](https://pypi.org/project/shimmy/1.2.1/)*

### Shimmy 1.2.1 Release Notes:

This is a minor hotfix which solves an issue where the Melting Pot dockerfile was not running successfully, leading to CI failures and making our install scripts fail.

Note: DeepMind is working towards fully pip-installable modules for `dmlab2d` ([link](https://github.com/deepmind/lab2d/deployments/activity_log?environment=pypi))and `meltingpot` ([link](https://github.com/deepmind/meltingpot/deployments/activity_log?environment=pypi)), but both are currently in pre-release alpha stage, and currently are not fully functional for our usage.

#### Bug Fixes

* Fix meltingpot dockerfile ([https://github.com/Farama-Foundation/Shimmy/pull/102](https://github.com/Farama-Foundation/Shimmy/pull/102))
* Fix meltingpot install script ([https://github.com/Farama-Foundation/Shimmy/pull/103](https://github.com/Farama-Foundation/Shimmy/pull/103))

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.2.0…v1.2.1](https://github.com/Farama-Foundation/Shimmy/compare/v1.2.0...v1.2.1)

## Shimmy 1.2.0

*Released on 2023-07-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/shimmy/1.2.0/)*

### Shimmy 1.2.0 Release Notes:

This release drops Python 3.7 support in favor of Python 3.11, updates the OpenSpiel wrapper to be fully consistent with PettingZoo including seeding and observation/action spaces, and includes some minor documentation updates. This release also fixes minor compatibility issues with Gymnasium 0.29.0 and PettingZoo 1.24.0, which is being released alongside this release.

#### Breaking Changes

* Python 3.7 has reached its end of life support ([link](https://endoflife.date/python)), therefore, we have dropped support for it in favor of 3.11.
* Observation spaces and action spaces in OpenSpiel wrapper are now indexed by agent name, rather than agent ID, to match PettingZoo
  * This brings the wrapper to fully match PettingZoo’s environment format, enabling easier usage with wrappers and external training libraries

#### New Features and Improvements

* Python 3.11 support has been added ([https://github.com/Farama-Foundation/Shimmy/pull/100](https://github.com/Farama-Foundation/Shimmy/pull/100))
* Update pre-commit config to match Gymnasium ([https://github.com/Farama-Foundation/Shimmy/pull/99](https://github.com/Farama-Foundation/Shimmy/pull/99))
  * CI now ensures proper formatting for toml and yml files, checks that shell scripts have shebangs and can be executed, etc.

#### Bug Fixes

* OpenSpiel wrapper: fix obs/action space, seeding, and reset config ([https://github.com/Farama-Foundation/Shimmy/pull/96](https://github.com/Farama-Foundation/Shimmy/pull/96))
* OpenSpiel wrapper: fix calling reset() with no seed, make obs/act spaces fully match PettingZoo ([https://github.com/Farama-Foundation/Shimmy/pull/97](https://github.com/Farama-Foundation/Shimmy/pull/97))

#### Documentation Updates

* Add badges: pre-commit, black, DOI badge from Zenodo ([https://github.com/Farama-Foundation/Shimmy/pull/95](https://github.com/Farama-Foundation/Shimmy/pull/95))
* Fix documentation for installing multiple extras to be correct syntax ([https://github.com/Farama-Foundation/Shimmy/pull/93](https://github.com/Farama-Foundation/Shimmy/pull/93))

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.1.0…v1.2.0](https://github.com/Farama-Foundation/Shimmy/compare/v1.1.0...v1.2.0)

## Shimmy 1.1.0

*Released on 2023-06-15 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/shimmy/1.1.0/)*

### **Shimmy 1.1.0 Release Notes:**

This is a small bug fix release which fixes rendering issues in the dm-control compatibility wrapper.

#### Breaking changes

* The dm-control compatibility environment used the `env.control_timesteps()` for the render frames per second (`render_fps`), however, this value is the interval between actions per seconds, i.e., `0.04`. This was fixed to be the actual `fps`, by multiplying by 1000. ([https://github.com/Farama-Foundation/Shimmy/pull/91](https://github.com/Farama-Foundation/Shimmy/pull/91))
* A `dt` attribute was added to the dm-control compatibility environment that is equivalent to the mujoco environment `dt` attribute. ([https://github.com/Farama-Foundation/Shimmy/pull/91](https://github.com/Farama-Foundation/Shimmy/pull/91))
* Modified the rendering in dm-control compatibility, removing `render_height`, `render_width`, `camera_id` and `scene_callback` in favor of `render_kwargs`.  ([https://github.com/Farama-Foundation/Shimmy/pull/92](https://github.com/Farama-Foundation/Shimmy/pull/92))
  * As such users should specify kwargs in the dm-control engine render function, i.e., `height`, `width`, `camera_id` and `scene_callback`.
  * Additionally, this will use the default dm-control arguments unless overridden by the user `render_kwargs`.

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.0.1…v1.1.0](https://github.com/Farama-Foundation/Shimmy/compare/v1.0.1...v1.1.0)

## Shimmy 1.0.1

*Released on 2023-05-24 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.0.1) - [PyPI](https://pypi.org/project/shimmy/1.0.1/)*

### **Shimmy 1.0.1 Release Notes:**

This release is a small hotfix which updates the multi-agent environments to PettingZoo 1.23.0, and fixes seeding issues with OpenSpiel and DM control multi-agent. It also fixes setup.py to properly install gym v21, and updates testing accordingly. Documentation updates include minor quality of life changes.

#### **Bug Fixes**

* Update DM control multi agent and melting pot to PettingZoo 1.23.0 API, fix seeding ([https://github.com/Farama-Foundation/Shimmy/pull/87](https://github.com/Farama-Foundation/Shimmy/pull/87))
* Update OpenSpiel to PettingZoo 1.23.0 API, fix API test & seeding ([https://github.com/Farama-Foundation/Shimmy/pull/80](https://github.com/Farama-Foundation/Shimmy/pull/80))
* Fix setup.py for gym v21 ([https://github.com/Farama-Foundation/Shimmy/pull/88](https://github.com/Farama-Foundation/Shimmy/pull/88))

#### **Documentation Updates**

* Allow users to view source code of referenced objects on the website ([https://github.com/Farama-Foundation/Shimmy/pull/78](https://github.com/Farama-Foundation/Shimmy/pull/78))
* Add text logo to homepage, matching other Farama sites ([https://github.com/Farama-Foundation/Shimmy/pull/79](https://github.com/Farama-Foundation/Shimmy/pull/79))
* Fix homepage mobile images being squished ([https://github.com/Farama-Foundation/Shimmy/pull/81](https://github.com/Farama-Foundation/Shimmy/pull/81))
* Fix typo on homepage image grid ([https://github.com/Farama-Foundation/Shimmy/pull/86](https://github.com/Farama-Foundation/Shimmy/pull/86))
* Create CITATION.cff to allow easier citation of the repository ([https://github.com/Farama-Foundation/Shimmy/pull/83](https://github.com/Farama-Foundation/Shimmy/pull/83))

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v1.0.0…v1.0.1](https://github.com/Farama-Foundation/Shimmy/compare/v1.0.0...v1.0.1)

## Shimmy 1.0.0: Shimmy Becomes Mature

*Released on 2023-04-25 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.0.0) - [PyPI](https://pypi.org/project/shimmy/1.0.0/)*

### **Shimmy 1.0.0 Release Notes:**

We are excited to announce the mature release of [Shimmy](https://shimmy.farama.org/), an API compatibility tool for converting external RL environments to the [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) APIs. This allows users to access a wide range of single and multi-agent environments, all under a single standard API.

Within Reinforcement learning (RL), a number of API’s are used to implement environments, with limited ability to convert between them. This makes training agents across different APIs highly difficult. Shimmy addresses this issue by integrating a range of APIs into the Farama ecosystem. This is part of the [Farama Foundation](https://farama.org/)’s greater goal of creating a unified and user-friendly ecosystem for open-source reinforcement learning software, for both research and industry.

We plan to maintain Shimmy for the long term, and are welcome to new contributions or suggestions. Future plans include general [DM Env](https://github.com/deepmind/dm_env) and [DM lab2d](https://github.com/deepmind/lab2d) support, and additional environments such as [ai-safety-gridworlds](https://github.com/deepmind/ai-safety-gridworlds).

Shimmy’s documentation can be found at [shimmy.farama.org](https://shimmy.farama.org/). This includes an overview of each environment with screenshots, installation instructions, full usage scripts, and API information.

### Environments

#### Single-agent (Gymnasium wrappers):

* [Arcade Learning Environments](https://github.com/mgbellemare/Arcade-Learning-Environment)
* [DeepMind Behavior Suite](https://shimmy.farama.org/contents/bsuite/)
* [DeepMind Control](https://github.com/deepmind/dm_control/)
* [DeepMind Lab](https://github.com/deepmind/lab)
* [OpenAI Gym](https://github.com/openai/gym) - [V21](https://github.com/openai/gym/releases/tag/v0.21.0)
* [OpenAI Gym](https://github.com/openai/gym) - [V26](https://github.com/openai/gym/releases/tag/0.26.0) (breaking API change)

#### Multi-agent (PettingZoo wrappers):

* [DeepMind OpenSpiel](https://github.com/deepmind/open_spiel)
* [DeepMind Control: Soccer](https://github.com/deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md)
* [DeepMind Melting Pot](https://github.com/deepmind/meltingpot)

Single-agent environments can be easily loaded using Gymnasium’s [registry](https://gymnasium.farama.org/api/registry/) and `make()` function as follows:

```default
import gymnasium as gym
env = gym.make("dm_control/acrobot-swingup_sparse-v0", render_mode="human")
```

Multi-agent environments can be loaded with PettingZoo as follows:

```default
from shimmy import MeltingPotCompatibilityV0
env = MeltingPotCompatibilityV0(substrate_name="prisoners_dilemma_in_the_matrix__arena", render_mode="human")
```

### Breaking Changes

`OpenspielCompatibilityV0` has been renamed to `OpenSpielCompatibilityV0` (correct spelling of [OpenSpiel](https://github.com/deepmind/open_spiel))

Since the v0.21.0 release, the `setup.py` has been updated to include separate install options for gym V21 and V26:

* Instead of `pip install shimmy[gym]`, you must select either: `pip install shimmy[gym-v21]` or `pip install shimmy[gym-v26]`

### New Features and Improvements

This release adds support for three additional environments:

* [DeepMind Lab](https://github.com/deepmind/lab) (single-agent)
* [DeepMind Behavior Suite](https://shimmy.farama.org/contents/bsuite/) (single-agent)
* [DeepMind Melting Pot](https://github.com/deepmind/meltingpot) (multi-agent)

This release also expands automated testing to cover each environment ([#51](https://github.com/Farama-Foundation/Shimmy/pull/51)) and adds pickling tests ([#53](https://github.com/Farama-Foundation/Shimmy/pull/53)), ensuring that each environment can be serialized/deserialized via [pickle](https://docs.python.org/3/library/pickle.html).

[Dockerfiles](https://docs.docker.com/engine/reference/builder/) have been expanded to cover each environment ([#52](https://github.com/Farama-Foundation/Shimmy/pull/52)), located in [/bin/](https://github.com/Farama-Foundation/Shimmy/tree/main/bin). These are primarily used for automated testing, but can also be used locally ([#65](https://github.com/Farama-Foundation/Shimmy/pull/65)), allowing environments to be used on any platform (see [Getting Started: Docker](https://shimmy.farama.org/content/getting_started/#docker) for more information).

The [DeepMind Lab](https://github.com/deepmind/lab) and [Melting Pot](https://github.com/deepmind/meltingpot) environments are not available in distributed releases (via [PyPi](https://pypi.org/) or elsewhere), and thus cannot be easily installed via `pip install`. For these environments, we provide full [installation scripts](https://github.com/Farama-Foundation/Shimmy/tree/main/scripts) for both MacOS and Linux.

* [/scripts/install_dm_lab.sh](https://github.com/Farama-Foundation/Shimmy/blob/main/scripts/install_dm_lab.sh)
* [/scripts/install_melting_pot.sh](https://github.com/Farama-Foundation/Shimmy/blob/main/scripts/install_melting_pot.sh)

### Bug Fixes and Documentation Updates

This release includes a major documentation overhaul, updating the project to comply with Farama [Project Standards](https://farama.org/project_standards) ([#66](https://github.com/Farama-Foundation/Shimmy/pull/66)). This includes a [Getting Started](https://shimmy.farama.org/content/getting_started/) page, with installation information, and a [Basic Usage](https://shimmy.farama.org/content/basic_usage/) page, with reference information on using both single- and multi-agent environments.

Documentation has also been standardized to include descriptions of each environment, with links to documentation and related libraries, and images of the environment for reference ([#43](https://github.com/Farama-Foundation/Shimmy/pull/43), [#47](https://github.com/Farama-Foundation/Shimmy/pull/47) [#49](https://github.com/Farama-Foundation/Shimmy/pull/49)).

Full example usage scripts are now provided for each environment, allowing users to easily load and interact with an environment without prior knowledge.

Example: run a `dm-control` environment:

```default
observation, info = env.reset(seed=42)
for _ in range(1000):
   action = env.action_space.sample()  # this is where you would insert your policy
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()
```

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v0.2.1…v1.0.0](https://github.com/Farama-Foundation/Shimmy/compare/v0.2.1...v1.0.0)

## v0.2.1

*Released on 2023-02-17 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.2.1) - [PyPI](https://pypi.org/project/shimmy/0.2.1/)*

### Release

This is a minor release that fixes several bugs in dm-control, compatibility with gym `v0.21` along with bumping dm-control to `1.0.10` and ale-py to `0.8.1`.
Additionally, this changes `GymV22Environment` to `GymV21Environment` as the environment always implemented gym’s `v0.21` API rather than `v0.22`. Furthermore, removes a warning previously introduced in gymnasium `v0.27.1`.

#### Bug Fixes

* Fixed dm-control step termination and truncation, previously this was the opposite of the specification by @pseudo-rnd-thoughts and @ottofabianin in [https://github.com/Farama-Foundation/Shimmy/pull/30](https://github.com/Farama-Foundation/Shimmy/pull/30)
* Check if the default wrappers exist before stripping for compatibility with Gym `v0.21` by @nuance1979 in [https://github.com/Farama-Foundation/Shimmy/pull/34](https://github.com/Farama-Foundation/Shimmy/pull/34)
* Update the list of dm-control environments for 1.0.10 to include humanoid-cmu talk by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Shimmy/pull/36](https://github.com/Farama-Foundation/Shimmy/pull/36)
* Remove warning that `GymV22Environment` and `GymV26Environment` are overwritten and change `V22` to `V21` in the `GymV22Environment` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Shimmy/pull/29](https://github.com/Farama-Foundation/Shimmy/pull/29)
* Bump ale-py to `v0.8.1` which includes a number of bug fixes by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Shimmy/pull/37/](https://github.com/Farama-Foundation/Shimmy/pull/37/). For all the changes, read the [release notes](https://github.com/mgbellemare/Arcade-Learning-Environment/releases/tag/v0.8.1).

Finally, @jjshoots and @SiddarGu updated the documentation in [https://github.com/Farama-Foundation/Shimmy/pull/28](https://github.com/Farama-Foundation/Shimmy/pull/28) and [https://github.com/Farama-Foundation/Shimmy/pull/25](https://github.com/Farama-Foundation/Shimmy/pull/25) respectively.

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v0.2.0…v0.2.1](https://github.com/Farama-Foundation/Shimmy/compare/v0.2.0...v0.2.1)

## v0.2.0

*Released on 2022-12-14 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.2.0) - [PyPI](https://pypi.org/project/shimmy/0.2.0/)*

### Release notes

We update Shimmy for Gymnasium v0.27 and this release is not compatible with v0.26 with dm-control due to the Gymnasium Mujoco rendering changing.

New environments supported: dm-lab and dm-control multiagent (soccer)

#### Changes

* Add some friendly docs on how to get started by @vwxyzjn in [https://github.com/Farama-Foundation/Shimmy/pull/20](https://github.com/Farama-Foundation/Shimmy/pull/20)
* Update gym compatibility environment names by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Shimmy/pull/16](https://github.com/Farama-Foundation/Shimmy/pull/16)
* Add dm-lab (no tests yet) and dm-control-multiagent by @jjshoots in [https://github.com/Farama-Foundation/Shimmy/pull/7](https://github.com/Farama-Foundation/Shimmy/pull/7)
* Add `__getattr__` to Gym compatibility env to fix atari preprocessing issue, add registration of dm-lab compatibility environment. by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Shimmy/pull/22](https://github.com/Farama-Foundation/Shimmy/pull/22)

#### New Contributors

* @vwxyzjn made their first contribution in [https://github.com/Farama-Foundation/Shimmy/pull/20](https://github.com/Farama-Foundation/Shimmy/pull/20)

**Full Changelog**: [https://github.com/Farama-Foundation/Shimmy/compare/v0.1.0…v0.2.0](https://github.com/Farama-Foundation/Shimmy/compare/v0.1.0...v0.2.0)

## v0.1.0 (Initial release)

*Released on 2022-11-12 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.1.0) - [PyPI](https://pypi.org/project/shimmy/0.1.0/)*

Shimmy aims to provide compatibility for reinforcement learning environments to be compatible with Gymnasium or PettingZoo.

In this initial release, we provide compatibility for

* OpenAI Gym: We provide compatibility environments for V22 and V26 environments, `GymV22Environment-v0` and `GymV26Environment-v0`
* dm-control: suite, manipulation and locomotion (currently the soccer environments are not supported)
* atari: As ale-py had not added gymnasium support yet, shimmy adds the `AtariEnv` with a couple of very minor changes that are backward compatible with the gym environments.
* openspiel: We support a large number of the environments, however not all of them

We aim to have a website soon with install instructions for the different environments in the next few weeks

We are interested in supporting more environment APIs, please add a comment on [https://github.com/Farama-Foundation/Shimmy/issues/2](https://github.com/Farama-Foundation/Shimmy/issues/2)
