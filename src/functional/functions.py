import torch
import numpy as np
import random
from collections import deque
import copy
import json
# ... Other Imported Libraries
from src.functional.dummy_agent_file import train_step

############################################################################################################################################################

def action_selection(agent, env, select_policy: str="epsilon_greedy", epsilon: float=0.8):
    """
    Returns the action, either randomly or from the agent model, based on the epsilon-greedy policy.

    Args:
        agent_model: The agent model to use for action selection
        state: The current state of the environment
        epsilon (float): The probability of choosing a random action (exploration)
    Returns:
        tuple: The selected action, either randomly or from the agent model
    """
    legal = env.game.legal_moves()
    state = env.game.get_state()
    
    if select_policy == "epsilon_greedy":
        if np.random.rand() < epsilon:
            # Random action
            action = random.choice(legal)
            action = (0 if action[0] == "move" else 1,) + action[1:3] + ((0 if action[3] == "v" else 1,) if len(action) == 4 else ())
            return action
        
        logits_mw, logits_p0, logits_p1, logits_or = agent(encode(state))
        selected_action_idx = multi_head_select(legal, logits_mw, logits_p0, logits_p1, logits_or, "epsilon_greedy")
        return selected_action_idx
    elif select_policy == "stochastic":
        logits_mw, logits_p0, logits_p1, logits_or = agent(encode(state))
        selected_action_idx = multi_head_select(legal, logits_mw, logits_p0, logits_p1, logits_or, "stochastic")
        return selected_action_idx

def action_execution(env, action):
    """
    Executes the given action in the environment.

    Args:
        env: The environment in which to execute the action
        action: The action to execute
    """
    action = decode(env, action)
    env.game.step(action)

def update_replay(env, replay) -> None:
    """
    Updates the Replay Buffer. The next_state is the state in which the agent can take its next turn again

    Args:
        env: The environment in which to execute the action
        replay: The replay buffer to store the transition
    """
    if replay.current == None:
        return
    next_state = clean_state(env.game.get_state())
    selff, opponent = distance(env, replay.turn), distance(env, (replay.turn + 1) % 2)
    reward = (selff + opponent) / 2 - selff - 0.25
    state, action = replay.current
    replay.push((state,action,) + (torch.tensor([reward]), next_state, torch.tensor([0 if env.game.get_state()["winner"] == None else 1])))

############################################################################################################################################################

def encode(state: dict, starting_walls: int = 10) -> dict:
    """
    Encodes the state dict, provided by `env.game.get_state() -> state: dict`, into a torch tensor as input for the models

    Args:
        state (dict): State of the environment
        starting_walls (int): Number of walls each player starts with
    Returns:
        torch.Tensor: Of shape (6, 9, 9), representing the encoded state
    """
    board = torch.zeros((2,9,9), dtype=torch.float32)

    hwalls = [
        [0,0,0,0,0,0,0,0,0],
    ]
    for (y,x) in state["horiz_walls"]:
        board[0,x,y] = 1.0
        board[0,x,y+1] = 1.0

    for (x,y) in state["vert_walls"]:
        board[1,x,y] = 1.0
        board[1,x,y+1] = 1.0
    
    stats = [num for tuple in state["positions"] for num in tuple] + state["walls_remaining"]
    encoded_state = {"board": board, "stats": torch.tensor(stats, dtype=torch.float32)}

    return encoded_state

def decode(env, action_idx: torch.tensor):
    """
    Args:
        env (QuoridorEnv) : board environment
        q_values (torch.Tensor) : (1, 209) shape tensor model output corresponding to Q values for each possible action
    Returns:
        action : tuple of top action can be performed with env.game.step(action)
    """
    legal = env.game.legal_moves()

    try:
        action = ("wall" if action_idx[0].item() else "move", action_idx[1].item(), action_idx[2].item(), "h" if action_idx[3].item() else "v")
        if action[0] == "move":
            action = action[0:3]

        if action in legal:
            return action
        else:
            raise Exception(f"Illegal Action: {action_idx}")
    except Exception as err:
        print(err)

def clean_state(state_dict):
    """
    'Cleans' the 'state_dict', to not use Numpy Integers within the 'horiz_walls' and 'vert_walls' Items

    Args:
        state_dict: The State Dict, given by 'env.game.get_state()'
    Returns:
        state_dict: The 'Cleaned' State Dict
    """
    state_dict['horiz_walls'] = [(int(x),int(y)) for (x,y) in state_dict['horiz_walls']]
    state_dict['vert_walls'] = [(int(x),int(y)) for (x,y) in state_dict['vert_walls']]
    return state_dict

############################################################################################################################################################

def distance(env, player: int) -> int:
    """
    Calculates the distance of `player` to the `_check_win_condition` of the game environment

    Args:
        player (int): The integer associated with the given player
    Returns:
        int: Distance to the nearest win position
    """
    ## Copied and modified from env.game._can_reach_goal()
    board = env.game.board
        
    start = env.game.positions[player]
    queue = deque([start])
    visited = {start}
    distance = -1
    
    while queue:
        old_queue = copy.deepcopy(queue)
        new_queue = deque([])
        while old_queue:
            x, y = old_queue.popleft()
            
            # Check if current position satisfies win condition
            if env.game._check_win_position(player, (x, y)):
                return distance
                
            # Explore all adjacent positions
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                
                # Check bounds
                if not (0 <= nx < env.game.board_size and 0 <= ny < env.game.board_size):
                    continue
                    
                # Check if already visited
                if (nx, ny) in visited:
                    continue
                    
                # Check for wall blocking
                if board.wall_blocks((x, y), (nx, ny)):
                    continue
                    
                # Check if position is occupied (simple check)
                if (nx, ny) in env.game.positions:
                    continue
                    
                visited.add((nx, ny))
                new_queue.append((nx, ny))

        distance += 1
        queue = copy.deepcopy(new_queue)
    
    raise Exception(f"Continuation is Impossible")

def multi_head_select(legal, logits_mw, logits_p0, logits_p1, logits_or, mode="epsilon_greedy"):
    """
    Selects and Returns the 'Action Index', given the Output of a Multi-Head Agent/Network (as Parameters). Applies a Masking Technique to Ensure Only Legal Actions are Returned.

    Args:
        legal: The Possible Legal Actions given from 'env.game.legal_moves()'
        logits_mw: Agent Logits for 'Move' and 'Wall' actions
        logits_p0: Agent Logits for the First (i.e. Zero) 'Position' actions
        logits_p1: Agent Logits for the Second (i.e. One) 'Position' actions
        logits_or: Agent Logits for 'v(ertical)' and 'h(orizontal)' Orientation actions
        mode: The Action Selection Method to Use, between 'epsilon_greedy' (default), and 'stochastic'
    Returns:
        action_idx: The 'Action Index' to Decode and the Execute
    """
    _mw = [False,False]
    for action in legal:
        if not all(_mw):
            if action[0] == "move":
                _mw[0] = True
            else:
                _mw[1] = True
        else:
            break
    mw_mask = torch.FloatTensor([(0 if mw else -1e9) for mw in _mw])
    masked_mw = mw_mask + logits_mw
    select_mw = torch.multinomial(torch.softmax(masked_mw, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(masked_mw).item()
    act_mw = "move" if select_mw == 0 else "wall"

    _p0 = [False]*9
    for action in legal:
        if not all(_p0):
            if action[0] == act_mw:
                if not _p0[action[1]]:
                    _p0[action[1]] = True
        else:
            break
    p0_mask = torch.FloatTensor([(0 if p0 else -1e9) for p0 in _p0])
    masked_p0 = p0_mask + logits_p0
    select_p0 = torch.multinomial(torch.softmax(masked_p0, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(masked_p0).item()

    _p1 = [False]*9
    for action in legal:
        if not all(_p1):
            if action[0:2] == (act_mw,select_p0):
                if not _p1[action[2]]:
                    _p1[action[2]] = True
        else:
            break
    p1_mask = torch.FloatTensor([(0 if p1 else -1e9) for p1 in _p1])
    masked_p1 = p1_mask + logits_p1
    select_p1 = torch.multinomial(torch.softmax(masked_p1, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(masked_p1).item()

    _or = [False,False]
    if act_mw == "wall":
        for action in legal:
            if not all(_or):
                if action[0:3] == (act_mw,select_p0,select_p1):
                    if action[3] == "v":
                        _or[0] = True
                    else:
                        _or[1] = True
            else:
                break
    or_mask = torch.FloatTensor([(0 if ior else -1e9) for ior in _or])
    masked_or = or_mask + logits_or
    select_or = torch.multinomial(torch.softmax(masked_or, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(masked_or).item()
    act_or = "v" if select_or == 0 else "h"

    action = (act_mw, select_p0, select_p1, act_or)
    action = action[0:3] if action[0] == "move" else action

    action_idx = torch.ByteTensor([select_mw, select_p0, select_p1, select_or])
    return action_idx

############################################################################################################################################################

def training(agent_1, agent_2, replay_1, replay_2, env, num_episodes: int=1000, num_iterations: int=1000, update_freq: int=100):
    """
    Encapsulates and Performs the Training Process of the Two Agents

    Args:
        agent_1: Agent 1
        agent_2: Agent 2
        replay_1: Replay Buffer for Agent 1
        replay_2: Replay Buffer for Agent 2
        env: The Quoridor Game Environment
        num_episodes: Number of Episodes/Epochs/Games to be Played
        num_iterations: Number of Iterations per Game
        update_freq: Frequency of Total Iterations, Required to Perform the 'train_step' Function for Both Agents
    """
    tot_iter = 0
    for episode in range(1, num_episodes + 1):
        env.game.reset()
        for iteration in range(1, num_iterations + 1):
            if (tot_iter+iteration) % update_freq == 0:
                train_step(agent_1, replay_1)
                train_step(agent_2, replay_2)

            state = clean_state(env.game.get_state())
            action = action_selection(agent_1, env, "stochastic")
            replay_1.current = (state, action)
            action_execution(env, action)
            update_replay(env, replay_2)

            if env.game.get_state()["winner"] != None:
                update_replay(env, replay_1)
                replay_1.current = (clean_state(env.game.get_state()), None)
                break
            
            state = clean_state(env.game.get_state())
            action = action_selection(agent_2, env, "stochastic")
            replay_2.current = (state, action)
            action_execution(env, action)
            update_replay(env, replay_1)

            if env.game.get_state()["winner"] != None:
                update_replay(env, replay_2)
                replay_2.current = (clean_state(env.game.get_state()), None)
                break
        tot_iter += iteration

def testing(agent_1, agent_2, env, num_episodes=1000, num_iterations=1000):
    env.reset()
    for episode in range(1, num_episodes + 1):
        for iteration in range(1, num_iterations + 1):
            action = action_selection(agent_1, env, "stochastic")
            action_execution(env, action)

            if env.game.get_state()["winner"] != None:
                break

            action = action_selection(agent_2, env, "stochastic")
            action_execution(env, action)

            if env.game.get_state()["winner"] != None:
                break
