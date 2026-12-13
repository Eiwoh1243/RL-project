from src.functional.functions import action_selection, action_execution, encode, decode, training, testing
from quoridor_env.quoridor_sim.quoridor_env import QuoridorEnv
env = QuoridorEnv()
env.reset()

def test_not_implemented():
    assert not (NotImplementedError is encode(env.game.get_state()))
    assert not (NotImplementedError is decode(encode(env.game.get_state())))
    assert not (NotImplementedError is action_selection(None, env))
    assert not (NotImplementedError is action_execution(None, env))
    assert not (NotImplementedError is training(None, None, env, num_games=0, num_episodes=0))
    assert not (NotImplementedError is testing(None, None, env, num_games=0, num_episodes=0))

def test_action_selection_execution():
    assert NotImplementedError is False, "Action selection and execution functions are not fully implemented yet"

def test_encode_decode():
    assert NotImplementedError is False, "Encode and Decode functions are not fully implemented yet"

def test_training_testing():
    assert NotImplementedError is False, "Training and Testing functions are not fully implemented yet"