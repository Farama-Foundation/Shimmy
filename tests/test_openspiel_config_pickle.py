"""Regression tests for pickling OpenSpiel compatibility environments.

`OpenSpielCompatibilityV0` uses `EzPickle` so that environments can be serialized
for checkpointing and distributed training. The `config` argument (OpenSpiel game
parameters) must round-trip through pickling, otherwise a restored environment
silently reloads the game with default parameters.
"""

import pickle

from shimmy.openspiel_compatibility import OpenSpielCompatibilityV0


def test_pickle_preserves_game_config():
    """A pickled env keeps its `config`, agent set, and per-agent spaces."""
    env = OpenSpielCompatibilityV0(game_name="hanabi", config={"players": 3})
    assert env.config == {"players": 3}

    restored = pickle.loads(pickle.dumps(env))

    assert restored.config == {"players": 3}
    assert restored.possible_agents == env.possible_agents
    assert len(restored.possible_agents) == 3
    for agent in env.possible_agents:
        assert restored.observation_space(agent) == env.observation_space(agent)
        assert restored.action_space(agent) == env.action_space(agent)

    # `reset()` reloads the game using the stored config, so the restored env
    # must keep the same number of agents and the same spaces after resetting.
    restored.reset()
    assert restored.possible_agents == env.possible_agents
    for agent in env.possible_agents:
        assert restored.observation_space(agent) == env.observation_space(agent)
        assert restored.action_space(agent) == env.action_space(agent)


def test_pickle_without_config():
    """Environments created without a config still round-trip with `config=None`."""
    env = OpenSpielCompatibilityV0(game_name="tic_tac_toe")

    restored = pickle.loads(pickle.dumps(env))

    assert restored.config is None
    assert restored.possible_agents == env.possible_agents
    restored.reset()
