import torch
import numpy as np
import random
# ... Other Imported Libraries

############################################################################################################################################################

def action_selection(agent_model, state, epsilon: float=0.8) -> tuple: # change None to actual type
    """
    Returns the action, either randomly or from the agent model, based on the epsilon-greedy policy.

    Args:
        agent_model: The agent model to use for action selection
        state: The current state of the environment
        epsilon (float): The probability of choosing a random action (exploration)
    Returns:
        tuple: The selected action, either randomly or from the agent model
    Courtesy of:
        Eiwoh1243
    """
    legal = state.game.legal_moves()
    
    if np.random.rand() < epsilon:
        # Random action
        action = random.choice(legal)
        return action

    state = encode(state) # change encode func to actual one
    with torch.no_grad():
        q_values = agent_model(state)
    move_indices = [encode_action(a) for a in legal]

    legal_q_values = q_values[0][move_indices]
    #index 
    best_action_index = torch.argmax(legal_q_values).item()
    #action
    best_action = legal[best_action_index]
    # if want return index action put return best_action_index
    return best_action

def action_execution(env, action, replay) -> None: # replay 
    """
    Executes the given action in the environment and stores the transition in the replay buffer.

    Args:
        env: The environment in which to execute the action
        action: The action to execute
        replay: The replay buffer to store the transition
    Courtesy of:
        Eiwoh1243
    """
    state = env.game.get_state()
    #legal = state.game.legal_moves()
    env.game.step(action)
    new_state = env.game.get_state()

    replay.push((state, action, new_state))# change to what the replay need 

def encode_action(legal_action: tuple) -> int:
    """
    Encodes a legal action into an integer representation.

    Args:
        legal_action (tuple): The legal action to encode
    Returns:
        int: The encoded action
    Courtesy of:
        InfernalView
    """
    action = 0
    action += 0 if legal_action[0] == "move" else 81
    try:
        action += 0 if legal_action[3] == "v" else 81
    except IndexError:
        pass
    action += legal_action[1] * 9 + legal_action[2]
    return int(action)

############################################################################################################################################################

def encode(state: dict, starting_walls: int = 10) -> torch.Tensor:
    """
    Encodes the state dict, provided by `env.game.get_state() -> state: dict`, into a torch tensor as input for the models

    Args:
        state (dict): State of the environment
        starting_walls (int): Number of walls each player starts with
    Returns:
        torch.Tensor: Of shape (6, 9, 9), representing the encoded state
    Courtesy of:
        rabbitCat04
    """
    board = torch.zeros((6,9,9), dtype=torch.float32)

    hwalls = [
        [0,0,0,0,0,0,0,0,0],
    ]
    for (y,x) in state["horiz_walls"]:
        board[0,x,y] = 1.0
        board[0,x,y+1] = 1.0

    for (x,y) in state["vert_walls"]:
        board[1,x,y] = 1.0
        board[1,x,y+1] = 1.0

    for player, (x,y) in enumerate(state["positions"]):
        board[2+player,x,y] = 1.0

    for player, walls in enumerate(state["walls_remaining"]):
        board[4 + player].fill_(walls / starting_walls)

    return board

def decode(action_int: int) -> tuple:
    return NotImplementedError

############################################################################################################################################################

def training(agent_1, agent_2, env, num_episodes: int=1000, num_iterations: int=1000, replay_1=None, replay_2=None, update_freq: int=100):
    env.reset()
    for episode in range(1, num_episodes + 1):
        for iteration in range(1, num_iterations + 1):
            if iteration % update_freq == 0:
                train_step(agent_1, replay_1)
                train_step(agent_2, replay_2)

            action_tensor = action_selection(agent_1, env)
            action_execution(action_tensor, env, replay_1)

            if env.game.get_state()["winner"] != None:
                break

            action_tensor = action_selection(agent_2, env)
            action_execution(action_tensor, env, replay_2)

            if env.game.get_state()["winner"] != None:
                break

def testing(agent_1, agent_2, env, num_episodes=1000, num_iterations=1000):
    env.reset()
    for episode in range(1, num_episodes + 1):
        for iteration in range(1, num_iterations + 1):
            action_tensor = action_selection(agent_1, env)
            action_execution(action_tensor, env)

            if env.game.get_state()["winner"] != None:
                break

            action_tensor = action_selection(agent_2, env)
            action_execution(action_tensor, env)

            if env.game.get_state()["winner"] != None:
                break
