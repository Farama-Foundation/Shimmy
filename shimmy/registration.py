"""Registers environments within gymnasium for optional modules."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import numpy as np
from gymnasium.envs.registration import register, registry

from shimmy.utils.envs_configs import (
    DM_CONTROL_MANIPULATION_ENVS,
    DM_CONTROL_SUITE_ENVS,
)


def _register_dm_control_envs():
    """Registers all dm-control environments in gymnasium."""
    try:
        import dm_control
    except ImportError:
        return

    from shimmy.dm_control_compatibility import DmControlCompatibilityV0

    # Add generic environment support
    def _make_dm_control_generic_env(env, **render_kwargs):
        return DmControlCompatibilityV0(env, **render_kwargs)

    register("dm_control/compatibility-env-v0", _make_dm_control_generic_env)

    # Register all suite environments
    import dm_control.suite

    def _register_locomotion_envs():
        try:
            from dm_control import composer
            from dm_control.locomotion.examples import basic_cmu_2019, basic_rodent_2020
        except ImportError:
            print(
                "Warning, registration of `dm_control` locomotion envs has failed due to an ImportError"
            )
            return

        def _make_dm_control_example_locomotion_env(
            env_fn: Callable[[np.random.RandomState | None], composer.Environment],
            random_state: np.random.RandomState | None = None,
            **render_kwargs,
        ):
            return DmControlCompatibilityV0(env_fn(random_state), **render_kwargs)

        for locomotion_env, nondeterministic in (
            (basic_cmu_2019.cmu_humanoid_run_walls, False),
            (basic_cmu_2019.cmu_humanoid_run_gaps, False),
            (basic_cmu_2019.cmu_humanoid_go_to_target, False),
            (basic_cmu_2019.cmu_humanoid_maze_forage, True),
            (basic_cmu_2019.cmu_humanoid_heterogeneous_forage, True),
            (basic_rodent_2020.rodent_escape_bowl, False),
            (basic_rodent_2020.rodent_run_gaps, False),
            (basic_rodent_2020.rodent_maze_forage, True),
            (basic_rodent_2020.rodent_two_touch, True),
            # (cmu_2020_tracking.cmu_humanoid_tracking, False),
        ):
            register(
                f"dm_control/{locomotion_env.__name__.title().replace('_', '')}-v0",
                partial(_make_dm_control_example_locomotion_env, env_fn=locomotion_env),
                nondeterministic=nondeterministic,
            )

    def _make_dm_control_suite_env(
        domain_name: str,
        task_name: str,
        task_kwargs: dict[str, Any] | None = None,
        environment_kwargs: dict[str, Any] | None = None,
        visualize_reward: bool = False,
        **render_kwargs,
    ):
        """The entry_point function for registration of dm-control environments."""
        env = dm_control.suite.load(
            domain_name=domain_name,
            task_name=task_name,
            task_kwargs=task_kwargs,
            environment_kwargs=environment_kwargs,
            visualize_reward=visualize_reward,
        )
        return DmControlCompatibilityV0(env, **render_kwargs)

    for _domain_name, _task_name in DM_CONTROL_SUITE_ENVS:
        register(
            f"dm_control/{_domain_name}-{_task_name}-v0",
            partial(
                _make_dm_control_suite_env,
                domain_name=_domain_name,
                task_name=_task_name,
            ),
        )

    # Register all example locomotion environments
    # Listed in https://github.com/deepmind/dm_control/blob/main/dm_control/locomotion/examples/examples_test.py
    _register_locomotion_envs()

    # Register all manipulation environments
    import dm_control.manipulation

    def _make_dm_control_manipulation_env(env_name: str, **render_kwargs):
        env = dm_control.manipulation.load(env_name)
        return DmControlCompatibilityV0(env, **render_kwargs)

    for env_name in DM_CONTROL_MANIPULATION_ENVS:
        register(
            f"dm_control/{env_name}-v0",
            partial(_make_dm_control_manipulation_env, env_name=env_name),
            nondeterministic=env_name.startswith("reassemble_5_bricks_random_order"),
        )


def _register_android_envs():
    """Registers a generic AndroidEnv compatibility env in gymnasium."""
    try:
        import android_env  # noqa: F401
    except ImportError:
        return

    from shimmy.android_env_compatibility import AndroidEnvCompatibilityV0

    def _make_android_env_generic_env(env, **kwargs):
        return AndroidEnvCompatibilityV0(env, **kwargs)

    register("android_env/compatibility-env-v0", _make_android_env_generic_env)


def register_gymnasium_envs():
    """This function is called when gymnasium is imported."""
    if "GymV26Environment-v0" in registry:
        registry.pop("GymV26Environment-v0")
    register(
        id="GymV26Environment-v0",
        entry_point="shimmy.openai_gym_compatibility:GymV26CompatibilityV0",
    )
    if "GymV21Environment-v0" in registry:
        registry.pop("GymV21Environment-v0")
    register(
        id="GymV21Environment-v0",
        entry_point="shimmy.openai_gym_compatibility:GymV21CompatibilityV0",
    )

    _register_dm_control_envs()
    _register_android_envs()


def register_pettingzoo_envs():
    """Registers the PettingZoo environments of Shimmy in the PettingZoo registry, so `pettingzoo.make` can create them.

    An environment is only registered when its dependencies are installed. PettingZoo added its registry in 1.27,
    so nothing is registered with older PettingZoo versions.
    """
    try:
        import pyspiel  # noqa: F401
    except ImportError:
        has_openspiel = False
    else:
        has_openspiel = True

    try:
        import dm_control  # noqa: F401
    except ImportError:
        has_dm_control = False
    else:
        has_dm_control = True

    if not (has_openspiel or has_dm_control):
        return

    try:
        from pettingzoo import aec_registry, parallel_registry
        from pettingzoo import register as register_pettingzoo
    except ImportError:
        return

    if has_openspiel and "open_spiel/compatibility-env-v0" not in aec_registry:
        register_pettingzoo(
            "aec",
            "open_spiel/compatibility-env-v0",
            entry_point="shimmy.openspiel_compatibility:OpenSpielCompatibilityV0",
        )
    if (
        has_dm_control
        and "dm_control/multi-agent-compatibility-env-v0" not in parallel_registry
    ):
        register_pettingzoo(
            "parallel",
            "dm_control/multi-agent-compatibility-env-v0",
            entry_point="shimmy.dm_control_multiagent_compatibility:DmControlMultiAgentCompatibilityV0",
        )
