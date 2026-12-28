"""Tests the functionality of the DmControlCompatibility Wrapper on dm_control envs."""

import pickle
import warnings
from typing import Callable

import dm_control.suite
import dm_env
import gymnasium as gym
import numpy as np
import pytest
from dm_control import composer, manipulation
from dm_control.suite.wrappers import (
    action_noise,
    action_scale,
    mujoco_profiling,
    pixels,
)
from dm_env import specs
from gymnasium.envs.registration import registry
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence

import shimmy
from shimmy.dm_control_compatibility import DmControlCompatibilityV0
from shimmy.registration import DM_CONTROL_SUITE_ENVS
from shimmy.utils.dm_env import (
    _DISCRETE_ACCEPTS_DTYPE,
    dm_env_step2gym_step,
    dm_spec2gym_space,
)

gym.register_envs(shimmy)


DM_CONTROL_ENV_IDS = [
    env_id
    for env_id in registry
    if env_id.startswith("dm_control") and env_id != "dm_control/compatibility-env-v0"
]


def test_dm_control_suite_envs():
    """Tests that all DM_CONTROL_ENVS are equal to the known dm-control.suite tasks."""
    assert dm_control.suite.ALL_TASKS == DM_CONTROL_SUITE_ENVS


CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
        "Calling `env.close()` on the closed environment should be allowed, but it raised an exception: _data",
        "Calling `env.close()` on the closed environment should be allowed, but it raised an exception: 'Physics' object has no attribute '_data'",
        "Calling `env.close()` on the closed environment should be allowed, but it raised an exception: weakly-referenced object no longer exists",
    ]
]
CHECK_ENV_IGNORE_WARNINGS.append("`in1d` is deprecated. Use `np.isin` instead.")
CHECK_ENV_IGNORE_WARNINGS.append(
    "Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\n"
    "As an alternative, you can create a new view using np.reshape (with copy=False if needed)."
)


@pytest.mark.parametrize("env_id", DM_CONTROL_ENV_IDS)
def test_check_env(env_id):
    """Check that environment pass the gymnasium check_env."""
    env = gym.make(env_id, disable_env_checker=True)

    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(env.unwrapped)

    for warning_message in caught_warnings:
        assert isinstance(warning_message.message, Warning)
        if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise Error(f"Unexpected warning: {warning_message.message}")

    env.close()


@pytest.mark.parametrize("env_id", DM_CONTROL_ENV_IDS)
def test_seeding(env_id):
    """Test that dm-control seeding works."""
    env_1 = gym.make(env_id)
    env_2 = gym.make(env_id)

    if "lqr" in env_id or (env_1.spec is not None and env_1.spec.nondeterministic):
        # LQR fails this test currently.
        return

    obs_1, info_1 = env_1.reset(seed=42)
    obs_2, info_2 = env_2.reset(seed=42)
    assert data_equivalence(obs_1, obs_2)
    assert data_equivalence(info_1, info_2)
    for _ in range(10):
        actions = env_1.action_space.sample()
        obs_1, reward_1, term_1, trunc_1, info_1 = env_1.step(actions)
        obs_2, reward_2, term_2, trunc_2, info_2 = env_2.step(actions)
        assert data_equivalence(obs_1, obs_2)
        assert reward_1 == reward_2
        assert term_1 == term_2 and trunc_1 == trunc_2
        assert data_equivalence(info_1, info_2)

    env_1.close()
    env_2.close()


@pytest.mark.skip(
    reason="Fatal Python error: Segmentation fault (with or without EzPickle)"
)
@pytest.mark.parametrize("env_id", DM_CONTROL_ENV_IDS[0])
def test_pickle(env_id):
    """Test that dm-control seeding works."""
    env_1 = gym.make(env_id)
    env_2 = pickle.loads(pickle.dumps(env_1))

    if "lqr" in env_id or (env_1.spec is not None and env_1.spec.nondeterministic):
        # LQR fails this test currently.
        return

    obs_1, info_1 = env_1.reset(seed=42)
    obs_2, info_2 = env_2.reset(seed=42)
    assert data_equivalence(obs_1, obs_2)
    assert data_equivalence(info_1, info_2)
    for _ in range(100):
        actions = env_1.action_space.sample()
        obs_1, reward_1, term_1, trunc_1, info_1 = env_1.step(actions)
        obs_2, reward_2, term_2, trunc_2, info_2 = env_2.step(actions)
        assert data_equivalence(obs_1, obs_2)
        assert reward_1 == reward_2
        assert term_1 == term_2 and trunc_1 == trunc_2
        assert data_equivalence(info_1, info_2)

    env_1.close()
    env_2.close()


@pytest.mark.parametrize("camera_id", [-1, 0, 1])
def test_rendering_camera_id(camera_id):
    """Test that dm-control rendering works."""
    env = gym.make(
        DM_CONTROL_ENV_IDS[0],
        render_mode="rgb_array",
        render_kwargs=dict(camera_id=camera_id),
    )
    env.reset()
    frames = []
    for _ in range(10):
        frames.append(env.render())
        env.step(env.action_space.sample())

    env.close()


@pytest.mark.parametrize("height,width", [(84, 84), (48, 48), (128, 128), (100, 200)])
def test_rendering_multiple_cameras(height, width):
    """Test that multi_camera rendering mode works for dm-control environments."""
    env = gym.make(
        DM_CONTROL_ENV_IDS[0],
        render_mode="multi_camera",
        render_kwargs=dict(
            height=height,
            width=width,
        ),
    )
    env.reset()
    frames = []
    for _ in range(10):
        frames.append(env.render())
        env.step(env.action_space.sample())

    env.close()


@pytest.mark.parametrize("height,width", [(84, 84), (48, 48), (128, 128), (100, 200)])
def test_rendering_depth(height, width):
    """Test that depth rendering mode works for dm-control environments."""
    env = gym.make(
        DM_CONTROL_ENV_IDS[0],
        render_mode="depth_array",
        render_kwargs=dict(
            height=height,
            width=width,
        ),
    )
    env.reset()
    frames = []
    for _ in range(10):
        frames.append(env.render())
        env.step(env.action_space.sample())

    env.close()


@pytest.mark.parametrize("height,width", [(84, 84), (48, 48), (128, 128), (100, 200)])
def test_render_height_widths(height, width):
    """Tests that dm-control rendering heights and widths works."""
    env = gym.make(
        DM_CONTROL_ENV_IDS[0],
        render_mode="rgb_array",
        render_kwargs=dict(
            height=height,
            width=width,
        ),
    )
    env.reset()
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (height, width, 3), frame.shape

    env.close()


@pytest.mark.parametrize("render_mode", ["rgb_array", "depth_array"])
def test_rendering_list_modes(render_mode):
    """Test that `gym.make` supports the `_list` render modes of dm-control environments."""
    env = gym.make(DM_CONTROL_ENV_IDS[0], render_mode=render_mode)
    env.reset(seed=0)
    frame = env.render()
    env.close()

    env = gym.make(DM_CONTROL_ENV_IDS[0], render_mode=f"{render_mode}_list")
    env.reset(seed=0)
    for _ in range(2):
        env.step(env.action_space.sample())
    frames = env.render()

    assert isinstance(frames, list) and len(frames) == 3
    assert all(np.shape(f) == np.shape(frame) for f in frames)

    env.close()


@pytest.mark.skip(
    reason="This test is currently broken due to an issue with DM control and Gymnasium v29."
)
@pytest.mark.parametrize(
    "wrapper_fn",
    (
        action_noise.Wrapper,
        lambda x: action_scale.Wrapper(x, minimum=0, maximum=1),
        mujoco_profiling.Wrapper,
        pixels.Wrapper,
    ),
    ids=["action noise", "action scale", "mujoco profiling", "pixels"],
)
def test_dm_control_wrappers(
    wrapper_fn: Callable[[composer.Environment], composer.Environment],
):
    """Test the built-in dm-control wrappers."""
    dm_control_env = dm_control.suite.load(*DM_CONTROL_SUITE_ENVS[0])

    if wrapper_fn is action_noise.Wrapper and isinstance(
        dm_control_env, composer.Environment
    ):
        return
    wrapped_env = wrapper_fn(dm_control_env)
    env = DmControlCompatibilityV0(wrapped_env)

    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(env, skip_render_check=True)

    for warning_message in caught_warnings:
        assert isinstance(warning_message.message, Warning)
        if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise Error(f"Unexpected warning: {warning_message.message}")

    env = gym.make(
        "dm_control/compatibility-env-v0", env=wrapped_env, disable_env_checker=True
    )
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize(
    "wrapper_fn",
    (
        lambda x: action_scale.Wrapper(x, minimum=-1, maximum=1),
        lambda x: pixels.Wrapper(
            x,
            pixels_only=False,
            render_kwargs=dict(width=32, height=32, camera_id=0),
        ),
    ),
    ids=["action scale", "pixels"],
)
def test_wrapped_composer_seeding(wrapper_fn):
    """Test that `reset(seed)` reaches a composer env inside dm-control wrappers."""
    env = DmControlCompatibilityV0(wrapper_fn(manipulation.load("reach_site_features")))
    actions = [env.action_space.sample() for _ in range(5)]

    def rollout(seed):
        obs, _ = env.reset(seed=seed)
        observations = [obs]
        for action in actions:
            observations.append(env.step(action)[0])
        return observations

    first, second = rollout(seed=42), rollout(seed=42)
    for obs_1, obs_2 in zip(first, second):
        assert data_equivalence(obs_1, obs_2)

    assert not data_equivalence(first[0], rollout(seed=43)[0])

    env.close()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_discrete_array_keeps_its_dtype(dtype):
    """A converted `DiscreteArray` must report the dtype the spec asked for.

    `DiscreteArray` defaults to int32 while `spaces.Discrete` defaults to int64,
    so dropping the dtype produced a space whose own samples the spec rejects.
    `Array` and `BoundedArray` already carry `spec.dtype` across.
    """
    spec = specs.DiscreteArray(num_values=5, dtype=dtype)
    space = dm_spec2gym_space(spec)

    assert space.contains(spec.generate_value())

    if not _DISCRETE_ACCEPTS_DTYPE:
        pytest.skip("`spaces.Discrete` only takes a dtype from Gymnasium 1.3.0")

    assert np.dtype(space.dtype) == np.dtype(dtype)

    space.seed(0)
    for _ in range(20):
        # Raises if the sampled action does not match the spec's dtype.
        spec.validate(space.sample())


def test_missing_reward_defaults_to_zero():
    """None rewards (FIRST timesteps) must become 0, not crash."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=None,
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    _, reward, *_ = dm_env_step2gym_step(ts)
    assert reward == 0


def test_zero_float_reward_stays_float():
    """A zero float reward must stay a float. `reward or 0` turned 0.0 into int 0."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=0.0,
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    _, reward, *_ = dm_env_step2gym_step(ts)
    assert reward == 0.0
    assert type(reward) is float


def test_vector_reward_raises_type_error():
    """Gymnasium only supports scalar rewards, so a vector must raise TypeError."""
    vec = np.array([0.1, 0.2], dtype=np.float32)
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=vec,
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    with pytest.raises(TypeError, match="Gymnasium only supports scalar reward"):
        dm_env_step2gym_step(ts)


def test_zero_d_numpy_reward_is_accepted():
    """A 0-d numpy array reward must pass through without calling len()."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=np.array(0.0),
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    _, reward, *_ = dm_env_step2gym_step(ts)
    assert reward == 0.0
    assert np.ndim(reward) == 0


def test_numpy_scalar_reward_is_accepted():
    """A numpy scalar reward must pass through."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=np.float64(0.0),
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    _, reward, *_ = dm_env_step2gym_step(ts)
    assert reward == 0.0
    assert np.ndim(reward) == 0


def test_length_one_array_reward_unwraps_to_scalar():
    """A length-1 array unwraps to a scalar (ndim 0)."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=np.array([0.5]),
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    _, reward, *_ = dm_env_step2gym_step(ts)
    assert reward == 0.5
    assert np.ndim(reward) == 0


def test_shape_one_by_two_reward_raises_type_error():
    """len() == 1 is not enough: shape (1, 2) is still a vector and must raise."""
    ts = dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=np.array([[0.1, 0.2]]),
        discount=1.0,
        observation=np.array([0.0], dtype=np.float32),
    )
    with pytest.raises(TypeError, match="Gymnasium only supports scalar reward"):
        dm_env_step2gym_step(ts)


@pytest.mark.parametrize(
    "env_id, expected_fps",
    [
        ("dm_control/cartpole-balance-v0", 100.0),
        ("dm_control/walker-walk-v0", 40.0),
        ("dm_control/swimmer-swimmer6-v0", 33.333),
    ],
)
def test_render_fps_matches_control_timestep(env_id, expected_fps):
    """`metadata['render_fps']` should match `round(1 / control_timestep(), 3)`."""
    env = gym.make(env_id)
    try:
        assert env.metadata["render_fps"] == expected_fps
    finally:
        env.close()


def test_render_fps_metadata_not_shared_across_instances():
    """Updating `render_fps` on a new instance must not mutate an existing env's metadata."""
    env_fast = gym.make("dm_control/cartpole-balance-v0")
    env_slow = gym.make("dm_control/walker-walk-v0")
    try:
        assert env_fast.metadata["render_fps"] == 100.0
        assert env_slow.metadata["render_fps"] == 40.0
    finally:
        env_fast.close()
        env_slow.close()


@pytest.mark.parametrize(
    "env_id",
    ["dm_control/cartpole-balance-v0", "dm_control/reach_site_features-v0"],
)
def test_close_twice(env_id):
    """Closing an environment that is already closed must have no effect."""
    env = gym.make(env_id)
    env.reset(seed=0)
    env.close()
    env.close()


def test_close_inside_context_manager():
    """Leaving a `with` block must not fail after an explicit `close`."""
    with gym.make("dm_control/reach_site_features-v0") as env:
        env.reset(seed=0)
        env.close()
