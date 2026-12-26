import math

import torch
from torch import nn
from tqdm.auto import tqdm
import numpy as np
from quoridor_sim.quoridor_env import QuoridorEnv
from visual2 import QuoridorVisualizer
import copy
import random
from collections import deque
from pathlib import Path
import pickle
import time
import matplotlib.pyplot as plt
from new_env_board import NewBoard
# set up env
def update_new_walls(env):
    newboard = NewBoard(env.game.board_size)
    env.game.board = newboard
env = QuoridorEnv()
update_new_walls(env) 
env.reset()
state = env.game.get_state()


class NoiseLayer(nn.Linear): # add noise layer for Noisy DQN
    def __init__(self, in_features, out_features,sigma_init=0.017):
        super(NoiseLayer, self).__init__(in_features, out_features)
        self.sigma_weight = nn.Parameter(torch.full((out_features, in_features), sigma_init )) 
        self.reset_parameters()

    def reset_parameters(self):
        std =math.sqrt( 3 / math.sqrt(self.in_features))
        self.weight.data.uniform_(-std, std)

    def forward(self, input):

        if self.training:

            epsilon = torch.randn_like(self.sigma_weight)
            weight = self.weight + self.sigma_weight * epsilon
        else:
            weight = self.weight
        return nn.functional.linear(input, weight, self.bias)
        
class RainbowDQNAgent_Network(nn.Module): # Add Duelling DQN 
    def __init__(self, state_size, action_size):
        super(RainbowDQNAgent_Network, self).__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.adv = NoiseLayer(256, action_size)                 # noisy  dqn
        self.val = NoiseLayer(256, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        adv_act = self.adv(x)
        val_act = self.val(x)
        adv_mean = torch.mean(adv_act, dim=1, keepdim=True)
        out = val_act + adv_act - adv_mean
        return out

class ReplayBuffer:
    def __init__(self, capacity=100000,n_step=3,gamma=0.99):        #Add n-step DQn
        self.buffer = deque(maxlen=capacity)
        self.n_step_buffer = deque(maxlen=n_step)
        self.n_step = n_step
        self.gamma = gamma  

    def _get_n_step_info(self):
        _,_,reward, next_state, done, next_mask = self.n_step_buffer[-1]

        for step in reversed(list(self.n_step_buffer)[:-1]):
            s,a,r, n_s, d, n_m = step
            reward = r + self.gamma * reward * (1 - d)
            if d:
                next_state, done, next_mask = n_s, d, n_m
            else:
                next_state, done, next_mask = next_state, done, next_mask

        return reward, next_state, done, next_mask

    def push(self, state, action, reward, next_state, done, next_mask):

        self.n_step_buffer.append((state, action, reward, next_state, done, next_mask))

        if len(self.n_step_buffer) == self.n_step:
            n_step_reward, n_step_next_state, n_step_done, n_step_next_mask = self._get_n_step_info()
            begin_state, begin_action, _, _, _, _ = self.n_step_buffer[0]
            self.buffer.append(
                (begin_state, begin_action, n_step_reward, n_step_next_state, n_step_done, n_step_next_mask)
            )

        if done:
            while len(self.n_step_buffer) > 1:
                self.n_step_buffer.popleft()
                n_step_reward, n_step_next_state, n_step_done, n_step_next_mask = self._get_n_step_info()
                begin_state, begin_action, _, _, _, _ = self.n_step_buffer[0]
                self.buffer.append(
                    (begin_state, begin_action, n_step_reward, n_step_next_state, n_step_done, n_step_next_mask)
                )
                self.n_step_buffer.clear()  

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones, next_masks = zip(*batch)

        return (
            torch.stack(states).flatten(start_dim=1),
            torch.stack(actions).long().reshape(-1),
            torch.stack(rewards).float().reshape(-1),
            torch.stack(next_states).flatten(start_dim=1),
            torch.stack(dones).float().reshape(-1),
            torch.stack(next_masks).bool()
        )

    def __len__(self):
        return len(self.buffer)

def action_selection(agent_model, state, epsilon: float=0) -> tuple: # add noise layer cahnge eplision 0 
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

    obs = encode(state.game.get_state()).flatten().unsqueeze(0)  # 'state' is the env here
    with torch.no_grad():
        q_values = agent_model(obs)
    move_indices = [encode_action(a) for a in legal]

    legal_q_values = q_values[0][move_indices]
    #index 
    best_action_index = torch.argmax(legal_q_values).item()
    #action
    best_action = legal[best_action_index]
    # if want return index action put return best_action_index
    return best_action

def action_execution(env, action): # replay 
    """
    Executes the given action in the environment and stores the transition in the replay buffer.

    Args:
        env: The environment in which to execute the action
        action: The action to execute
        replay: The replay buffer to store the transition
    Courtesy of:
        Eiwoh1243
    """
    # encode BEFORE stepping: get_state() returns live lists that step() mutates
    state = encode(env.game.get_state())
    #legal = state.game.legal_moves()
    env.game.step(action)

    return state, encode_action(action) # change to what the replay need 

def store_transition(replay, state, action, env,
                     reward=0.0, done=False):
    next_state = encode(env.game.get_state())
    next_mask = torch.zeros(243, dtype=torch.bool)

    if not done:
        for move in env.game.legal_moves():
            next_mask[encode_action(move)] = True

    replay.push(
        state,
        torch.tensor(action, dtype=torch.long),
        torch.tensor(reward, dtype=torch.float32),
        next_state,
        torch.tensor(done, dtype=torch.float32),
        next_mask
    )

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

    for (x,y) in state["horiz_walls"]:
        board[0,x,y] = 1.0
        board[0,x+1,y] = 1.0  # same [x,y] layout as the other channels

    for (x,y) in state["vert_walls"]:
        board[1,x,y] = 1.0
        board[1,x,y+1] = 1.0

    for player, (x,y) in enumerate(state["positions"]):
        board[2+player,x,y] = 1.0

    for player, walls in enumerate(state["walls_remaining"]):
        board[4 + player].fill_(walls / starting_walls)

    return board

def training(agent_1, agent_2, env, num_episodes: int=1000, num_iterations: int=1000,
             replay_1=None, replay_2=None, update_freq: int=100,
             eps_start: float=1.0, eps_end: float=0.05, n_steps: int=3):
    agents = [agent_1, agent_2]
    replays = [replay_1 if replay_1 is not None else ReplayBuffer(n_step=n_steps, gamma=0.99),
               replay_2 if replay_2 is not None else ReplayBuffer(n_step=n_steps, gamma=0.99)]
    targets = [copy.deepcopy(a) for a in agents]
    optimizers = [torch.optim.Adam(a.parameters(), lr=1e-3) for a in agents]
    steps = [0, 0]

    for episode in tqdm(range(1, num_episodes + 1)):
        env.reset()
        previous = [None, None]
        # explore a lot at first, less later
        # epsilon = max(eps_end, eps_start - (eps_start - eps_end) * episode / num_episodes) 
        # noisy dqn no need epsilon
        for turn in range(2 * num_iterations):
            p = turn % 2
            if previous[p] is not None:
                store_transition(replays[p], *previous[p], env)

            action = action_selection(agents[p], env, 0)
            previous[p] = action_execution(env, action)
            winner = env.game.get_state()["winner"]

            if winner is not None:
                # the game is over: record the result for BOTH players
                for i in range(2):
                    if previous[i] is not None:
                        store_transition(replays[i], *previous[i], env,
                                         reward=1.0 if i == winner else -1.0, done=True)

            if train_step(agents[p], targets[p], replays[p], optimizers[p], n_steps) is not None:
                steps[p] += 1
                if steps[p] % update_freq == 0:
                    targets[p].load_state_dict(agents[p].state_dict())

            if winner is not None:
                break
    save_models(agent_1, agent_2)

def train_step(Main, target, replay, optimizer, n_steps, batch_size=64, gamma=0.99):

    if len(replay) < batch_size:
        return None

    states, actions, rewards, next_states, dones, next_masks = (replay.sample(batch_size))

    current_q = Main(states)
    current_q = current_q.gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)

    with torch.no_grad():               #Added Double DQN 
        next_q = Main(next_states)
        next_q = next_q.masked_fill(~next_masks, float("-inf"))
        Main_q_masked = next_q.argmax(dim=1)
        next_q_masked = target(next_states).gather(1, Main_q_masked.unsqueeze(1)).squeeze(1)
        # finished games have no legal moves: -inf * 0 would give NaN
        # next_q_masked = next_q_masked.masked_fill(dones.bool(), 0.0)
        target_q = rewards + (gamma**n_steps) * next_q_masked * (1 - dones)         #n-step dqn

    loss = ((current_q - target_q) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

def save_models(ac,bc):
    """
    Saves the (global) models `ac` and `bc` into `/models`
    """
    MODEL_DIR = Path("models")
    MODEL_DIR.mkdir(parents=True,exist_ok=True)

    MODEL_FILE_NAME = "rainbow1_0.pth"
    MODEL_FILE_PATH = MODEL_DIR / MODEL_FILE_NAME
    torch.save(obj=ac,f=MODEL_FILE_PATH)

    MODEL_FILE_NAME = "rainbow2_0.pth"
    MODEL_FILE_PATH = MODEL_DIR / MODEL_FILE_NAME
    torch.save(obj=bc,f=MODEL_FILE_PATH)

state_size = 6 * 9 * 9
action_size = 243

agent_1 = RainbowDQNAgent_Network(state_size, action_size)
agent_2 = RainbowDQNAgent_Network(state_size, action_size)

training(
    agent_1,
    agent_2,
    env,
    num_episodes=10,
    num_iterations=200,
    update_freq=100
)
def watch(agent_1, agent_2, env, delay: float=0.5, max_turns: int=200, epsilon: float=0.05):
    """
    Plays one game between the two agents and draws every move.
    """
    env.reset()
    viz = QuoridorVisualizer(env.game.board_size)
    viz.update(env.game.get_state())
    agents = [agent_1, agent_2]

    for turn in range(max_turns):
        action = action_selection(agents[turn % 2], env, epsilon)
        env.game.step(action)
        print(f"Turn {turn + 1}: player {turn % 2} -> {action}")
        viz.update(env.game.get_state())
        plt.pause(delay)

        winner = env.game.get_state()["winner"]
        if winner is not None:
            print(f"Player {winner} wins!")
            break
    else:
        print("No winner within the turn limit")

    plt.ioff()
    plt.show()


agent_1 = torch.load("models/rainbow1_0.pth", weights_only=False)
agent_2 = torch.load("models/rainbow2_0.pth", weights_only=False)
watch(agent_1, agent_2, env)