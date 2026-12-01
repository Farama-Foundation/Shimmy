"""Utility functions for the compatibility wrappers."""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any, cast

import gymnasium
import numpy as np
from dm_env.specs import Array, BoundedArray, DiscreteArray
from gymnasium import spaces

# `Discrete` only gained a `dtype` argument in Gymnasium 1.3.0, and this package
# supports 1.0.0 upwards, so the argument is passed only from 1.3.0 onwards.
_DISCRETE_ACCEPTS_DTYPE = tuple(
    int(part) for part in gymnasium.__version__.split(".")[:2]
) >= (1, 3)


def dm_spec2gym_space(spec) -> spaces.Space[Any]:
    """Converts a dm_env spec to a gymnasium space."""
    if isinstance(spec, (OrderedDict, dict)):
        return spaces.Dict(
            {key: dm_spec2gym_space(value) for key, value in copy.copy(spec).items()}
        )
    # not possible to use isinstance due to inheritance
    elif type(spec) is BoundedArray:
        low = np.broadcast_to(spec.minimum, spec.shape)
        high = np.broadcast_to(spec.maximum, spec.shape)
        return spaces.Box(
            low=low,
            high=high,
            shape=spec.shape,
            dtype=spec.dtype,  # pyright: ignore[reportGeneralTypeIssues]
        )
    elif type(spec) is Array:
        if np.issubdtype(spec.dtype, np.integer):
            low = np.iinfo(spec.dtype).min
            high = np.iinfo(spec.dtype).max
        elif np.issubdtype(spec.dtype, np.inexact):
            low = float("-inf")
            high = float("inf")
        elif spec.dtype == "bool":
            low = int(0)
            high = int(1)
        else:
            raise TypeError(f"Unknown dtype {spec.dtype} for spec {spec}.")

        return spaces.Box(
            low=low,
            high=high,
            shape=spec.shape,
            dtype=spec.dtype,  # pyright: ignore[reportGeneralTypeIssues]
        )
    elif type(spec) is DiscreteArray:
        # Both branches above carry `spec.dtype` into the space. Dropping it
        # here left the space reporting int64 while `DiscreteArray` defaults to
        # int32, so an action sampled from the space failed the spec's own
        # `validate()`.
        if _DISCRETE_ACCEPTS_DTYPE:
            return spaces.Discrete(
                spec.num_values,
                dtype=spec.dtype,  # pyright: ignore[reportGeneralTypeIssues]
            )
        return spaces.Discrete(spec.num_values)
    else:
        raise NotImplementedError(
            f"Cannot convert dm_spec to gymnasium space, unknown spec: {spec}, please report."
        )


def dm_obs2gym_obs(obs) -> np.ndarray | dict[str, Any]:
    """Converts a dm_env observation to a gymnasium observation.

    Array observations are converted to numpy arrays. Dict observations are converted recursively per key.

    Args:
        obs: The dm_env observation

    Returns:
        The Gymnasium-compatible observation.
    """
    if isinstance(obs, (OrderedDict, dict)):
        return {key: dm_obs2gym_obs(value) for key, value in copy.copy(obs).items()}
    else:
        return np.asarray(obs)


def dm_env_step2gym_step(
    timestep,
) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    """Converts a dm_env timestep to the required return info from Gymnasium step() function.

    Args:
        timestep: The dm_env timestep

    Returns:
        observation, reward, terminated, truncated, info.
    """
    obs = dm_obs2gym_obs(timestep.observation)

    # Gymnasium only supports scalar float-like rewards
    if hasattr(timestep.reward, "__getitem__"):
        if isinstance(timestep.reward, (np.floating, np.integer)):
            reward = timestep.reward
        elif isinstance(timestep.reward, np.ndarray) and timestep.reward.size == 1:
            reward = timestep.reward.item()
        elif isinstance(timestep.reward, (list, tuple)) and len(timestep.reward) == 1:
            reward = timestep.reward[0]
        else:
            raise TypeError(
                f"Gymnasium only supports scalar reward, got {timestep.reward}"
            )
    else:
        reward = timestep.reward if timestep.reward is not None else 0

    # set terminated and truncated
    terminated, truncated = False, False
    if timestep.last():
        # https://github.com/deepmind/dm_env/blob/master/docs/index.md#example-sequences
        if timestep.discount > 0:
            truncated = True
        else:
            terminated = True

    info = {
        "timestep.discount": timestep.discount,
        "timestep.step_type": timestep.step_type,
    }

    return (
        obs,
        cast(float, reward),
        terminated,
        truncated,
        info,
    )
