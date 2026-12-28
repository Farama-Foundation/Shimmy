"""Tests the functionality of the OpenSpielCompatibility wrapper on OpenSpiel envs."""

# pyright: reportGeneralTypeIssues=false
import pickle

import pettingzoo
import pyspiel
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import data_equivalence
from pettingzoo.test import api_test

import shimmy

ENV_ID = "open_spiel/compatibility-env-v0"
_PASSING_GAMES = [
    "2048",
    "amazons",
    "bargaining",
    "battleship",
    "blackjack",
    "blotto",
    "breakthrough",
    "bridge",
    "bridge_uncontested_bidding",
    "catch",
    "checkers",
    "chess",
    "cliff_walking",
    "clobber",
    "coin_game",
    "colored_trails",
    "connect_four",
    "coop_box_pushing",
    "coop_to_1p",
    "coordinated_mp",
    "cursor_go",
    "dark_chess",
    "dark_hex",
    "dark_hex_ir",
    "deep_sea",
    "euchre",
    "first_sealed_auction",
    "gin_rummy",
    "go",
    "goofspiel",
    "hanabi",
    "havannah",
    "hearts",
    "hex",
    "kriegspiel",
    "kuhn_poker",
    "laser_tag",
    "leduc_poker",
    "lewis_signaling",
    "liars_dice",
    "liars_dice_ir",
    "mancala",
    "markov_soccer",
    "matching_pennies_3p",
    "matrix_cd",
    "matrix_coordination",
    "matrix_mp",
    "matrix_pd",
    "matrix_rps",
    "matrix_rpsw",
    "matrix_sh",
    "matrix_shapleys_game",
    "mfg_crowd_modelling",
    "mfg_crowd_modelling_2d",
    "mfg_garnet",
    "morpion_solitaire",
    "negotiation",
    "nim",
    "oh_hell",
    "oshi_zumo",
    "othello",
    "oware",
    "pathfinding",
    "pentago",
    "phantom_go",
    "phantom_ttt",
    "phantom_ttt_ir",
    "pig",
    "quoridor",
    "rbc",
    "sheriff",
    "skat",
    "stones_and_gems",
    "tarok",
    "tic_tac_toe",
    "tiny_bridge_2p",
    "tiny_bridge_4p",
    "tiny_hanabi",
    "trade_comm",
    "ultimate_tic_tac_toe",
    "universal_poker",
    "y",
    "mfg_dynamic_routing",
    "backgammon",
    "solitaire",
]

# See https://github.com/deepmind/open_spiel/blob/efa004d8c5f5088224e49fdc198c5d74b6b600d0/open_spiel/python/tests/pyspiel_test.py#L162
_NON_DEFAULT_LOADABLE_GAMES = [
    "add_noise",
    "efg_game",
    "nfg_game" "misere",
    "turn_based_simultaneous_game",
    "normal_form_extensive_game",
    "repeated_game",
    "restricted_nash_response",
    "start_at",
    "zerosum",
]


def test_registry_only():
    from shimmy import openspiel_compatibility

    assert ENV_ID in pettingzoo.aec_registry
    assert ENV_ID not in pettingzoo.parallel_registry
    assert not hasattr(shimmy, "OpenSpielCompatibilityV0")
    assert not hasattr(openspiel_compatibility, "OpenSpielCompatibilityV0")


@pytest.mark.parametrize("game_name", _PASSING_GAMES)
def test_passing_games(game_name):
    """Tests the conversion of all OpenSpiel environments using the OpenSpielCompatibility wrapper."""
    for _ in range(5):
        env = pyspiel.load_game(game_name)
        env = pettingzoo.make("aec", ENV_ID, env=env, render_mode=None)

        # Skip api_test for Text observation spaces: PettingZoo's api_test
        # assumes all leaf spaces have .dtype, but Text spaces return plain strings.
        if not isinstance(env.observation_space(env.possible_agents[0]), spaces.Text):
            api_test(env)

        env.reset()
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            action = env.action_space(agent).sample(mask=info["action_mask"])
            env.step(action)


@pytest.mark.parametrize("game_name", _NON_DEFAULT_LOADABLE_GAMES)
def test_failing_games(game_name):
    """Ensures that failing OpenSpiel games are still failing."""
    with pytest.raises(pyspiel.SpielError):
        if game_name == "nfg_game":
            with pytest.raises(IndexError):
                test_passing_games(game_name)
        else:
            test_passing_games(game_name)


@pytest.mark.parametrize("game_name", _PASSING_GAMES)
def test_loading_env(game_name):
    """Tests the loading of all OpenSpiel environments using the OpenSpielCompatibility wrapper."""
    env = pettingzoo.make("aec", ENV_ID, game_name=game_name, render_mode=None)

    # Skip api_test for Text observation spaces: PettingZoo's api_test
    # assumes all leaf spaces have .dtype, but Text spaces return plain strings.
    if not isinstance(env.observation_space(env.possible_agents[0]), spaces.Text):
        api_test(env)

    # run through the environment
    env.reset()
    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        action = env.action_space(agent).sample(mask=info["action_mask"])
        env.step(action)
    env.close()


@pytest.mark.parametrize(
    "game",
    [
        pyspiel.load_game("go(board_size=9)"),
        pyspiel.load_game("kuhn_poker(players=3)"),
        pyspiel.load_game("hanabi(players=3)"),
        pyspiel.load_game("deep_sea(size=4)"),
        pyspiel.load_game("negotiation(num_items=4)"),
        pyspiel.load_game("misere(game=tic_tac_toe())"),
        # OpenSpiel cannot load this one by name
        pyspiel.create_matrix_game([[3, 0], [5, 1]], [[3, 5], [0, 1]]),
    ],
    ids=lambda game: game.get_type().short_name,
)
@pytest.mark.parametrize("seed", [None, 42])
def test_reset_keeps_game(game, seed):
    """Tests that reset() keeps the parameters of a game that was passed with `env`."""
    env = pettingzoo.make("aec", ENV_ID, env=game, render_mode=None)

    # the second reset has no seed, so it must not keep the seed of the first one
    for reset_seed in [seed, None]:
        env.reset(seed=reset_seed)

        assert env.game_state.num_players() == game.num_players()
        for agent in env.agents:
            assert env.action_space(agent).n == game.num_distinct_actions()
            assert env.observe(agent) in env.observation_space(agent)

    assert str(env.game_state.get_game()) == str(game)
    env.close()


@pytest.mark.parametrize("game_name", _PASSING_GAMES)
def test_seeding(game_name):
    """Tests the seeding of the OpenSpielCompatibility wrapper."""
    # load envs
    env1 = pyspiel.load_game(game_name)
    env2 = pyspiel.load_game(game_name)

    # convert the environment
    env1 = pettingzoo.make("aec", ENV_ID, env=env1, render_mode=None)
    env2 = pettingzoo.make("aec", ENV_ID, env=env2, render_mode=None)
    env1.reset(seed=42)
    env2.reset(seed=42)

    agent1 = env1.agents[0]
    agent2 = env2.agents[0]

    a_space1 = env1.action_space(agent1)
    a_space1.seed(42)
    a_space2 = env2.action_space(agent2)
    a_space2.seed(42)

    for agent1, agent2 in zip(env1.agent_iter(), env2.agent_iter()):
        assert data_equivalence(agent1, agent2), f"Incorrect agent: {agent1} {agent2}"

        obs1, rew1, term1, trunc1, info1 = env1.last()
        obs2, rew2, term2, trunc2, info2 = env2.last()

        assert data_equivalence(obs1, obs2), f"Incorrect observations: {obs1} {obs2}"
        assert data_equivalence(rew1, rew2), f"Incorrect rewards: {rew1} {rew2}"
        assert data_equivalence(term1, term2), f"Incorrect terms: {term1} {term2}"
        assert data_equivalence(trunc1, trunc2), f"Incorrect truncs: {trunc1} {trunc2}"
        assert data_equivalence(info1, info2), f"Incorrect info: {info1} {info2}"

        action1 = a_space1.sample(mask=info1["action_mask"])
        action2 = a_space2.sample(mask=info2["action_mask"])

        assert data_equivalence(
            action1, action2
        ), f"Incorrect actions: {action1} {action2}"

        env1.step(action1)
        env2.step(action2)
    env1.close()
    env2.close()


@pytest.mark.parametrize("game_name", _PASSING_GAMES)
def test_pickle(game_name):
    """Tests that environments using the OpenSpielCompatibility wrapper can be serialized and deserialized with pickle."""
    env1 = pyspiel.load_game(game_name)
    env1 = pettingzoo.make("aec", ENV_ID, env=env1, render_mode=None)

    env2 = pickle.loads(pickle.dumps(env1))

    assert data_equivalence(
        env1.reset(seed=42), env2.reset(seed=42)
    ), "Incorrect return on reset()"

    agent1 = env1.agent_selection
    agent2 = env2.agent_selection
    assert data_equivalence(agent1, agent2), f"Incorrect agent: {agent1} {agent2}"

    a_space1 = env1.action_space(agent1)
    a_space1.seed(42)
    a_space2 = env2.action_space(agent2)
    a_space2.seed(42)

    for agent1, agent2 in zip(env1.agent_iter(), env2.agent_iter()):
        assert data_equivalence(agent1, agent2), f"Incorrect agent: {agent1} {agent2}"

        obs1, rew1, term1, trunc1, info1 = env1.last()
        obs2, rew2, term2, trunc2, info2 = env2.last()

        assert data_equivalence(obs1, obs2), f"Incorrect observations: {obs1} {obs2}"
        assert data_equivalence(rew1, rew2), f"Incorrect rewards: {rew1} {rew2}"
        assert data_equivalence(term1, term2), f"Incorrect terms: {term1} {term2}"
        assert data_equivalence(trunc1, trunc2), f"Incorrect truncs: {trunc1} {trunc2}"
        assert data_equivalence(info1, info2), f"Incorrect info: {info1} {info2}"

        action1 = a_space1.sample(mask=info1["action_mask"])
        action2 = a_space2.sample(mask=info2["action_mask"])

        assert data_equivalence(
            action1, action2
        ), f"Incorrect actions: {action1} {action2}"

        env1.step(action1)
        env2.step(action2)
    env1.close()
    env2.close()


@pytest.mark.parametrize(
    "game_name, actions",
    [
        # Two chance nodes deal the cards, then pass, bet, call is Kuhn's longest game.
        ("kuhn_poker", [0, 1, 1]),
        # A single simultaneous decision.
        ("matrix_rps", [0, 1]),
    ],
)
def test_full_game_terminates_without_truncation(game_name, actions):
    """Tests that chance outcomes and the final decision do not cause truncation."""
    env = pettingzoo.make("aec", ENV_ID, game_name=game_name, render_mode=None)
    env.reset(seed=42)

    for action in actions:
        assert not any(env.truncations.values())
        env.step(action)

    assert env.game_state.is_terminal()
    assert all(env.terminations.values())
    assert not any(env.truncations.values())
    env.close()
