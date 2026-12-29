# ... Other Imported Libraries
import torch
############################################################################################################################################################

def action_selection(agent, env):
    return NotImplementedError

def action_execution(action_tensor, env, replay_buffer=None):
    return NotImplementedError

############################################################################################################################################################

def encode(state: dict, starting_walls: int = 10) -> torch.Tensor:
    """
    Encodes the state dict, provided by `env.game.get_state() -> state: dict`, into a torch tensor as input for the models

    Args:
        state (dict): State of the environment
        starting_walls (int): Number of walls each player starts with
    Returns:
        torch.Tensor: Of size 243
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


def decode(env, q_values: list):
    """
    Args:
        env (QuoridorEnv) : board environment
        q_values (torch.Tensor) : (1, 209) shape tensor model output corresponding to Q values for each possible action
    Returns:
        action : tuple of top action can be performed with env.game.step(action)
    """
    try:
        q_values = q_values.squeeze(0).tolist()
    except Exception as err:
        print(f"Error in decoding: {err}")

    legal = env.game.legal_moves()

    all_moves = [('move', i, j) for i in range(0, 9) for j in range(0, 9)]
    all_vwalls = [('wall', i, j, 'v') for i in range(0, 8) for j in range(0, 8)]
    all_hwalls = [('wall', i, j, 'h') for i in range(0, 8) for j in range(0, 8)]
    all_actions = all_moves + all_vwalls + all_hwalls

    action_value = sorted(zip(q_values, all_actions), reverse=True)
    legal_action_value = [av for av in action_value if av[1] in legal]
    action = legal_action_value[0][1]

    return action

# from quoridor_sim.quoridor_env import QuoridorEnv
# import torch
# env = QuoridorEnv()
# a = decode(env, torch.Tensor([n for n in range(1, 210)]).reshape(1, 209))

############################################################################################################################################################


def training(agent_1, agent_2, env, num_episodes=1000, num_iterations=1000, replay_1=None, replay_2=None, update_freq=100):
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
