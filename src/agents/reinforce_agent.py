from src.functional.functions import training, testing
from src.functional.functions import action_execution, decode, distance, clean_state
from src.functional.classes import Standard_Replay_Buffer, Prioritized_Replay_Buffer
import random
import torch
import torch.nn as nn
from collections import deque
from tqdm import tqdm

class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.Conv2d(2,64,kernel_size=2,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,64,kernel_size=2,padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.net2 = nn.Sequential(
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
        )

    def forward(self, state):
        return self.net2(self.net1(state).squeeze())

class TabularEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
        )

    def forward(self, state):
        return self.net(state)

class DummyAgent(CNNEncoder, TabularEncoder):
    ## DUMMY AGENT CLASS. DO NOT WRITE. BUT USE THE CNN ARCHITECTURE PROVIDED BELOW.
    def __init__(self, turn):
        super().__init__()
        self.turn = turn
        self.cnn = CNNEncoder()
        self.tab = TabularEncoder()
        self.trunk = nn.Sequential(
            nn.Linear(64+64,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.Sigmoid(),
            nn.Linear(512,256),
            nn.ReLU(),
        )
        self.mp_head = nn.Sequential(
            nn.Linear(256,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.Sigmoid(),
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Linear(128,2),
            nn.ReLU(),
        )
        self.p0_head = nn.Sequential(
            nn.Linear(256,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.Sigmoid(),
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Linear(128,9),
            nn.ReLU(),
        )
        self.p1_head = nn.Sequential(
            nn.Linear(256,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.Sigmoid(),
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Linear(128,9),
            nn.ReLU(),
        )
        self.or_head = nn.Sequential(
            nn.Linear(256,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.Sigmoid(),
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Linear(128,2),
            nn.ReLU(),
        )

    def forward(self, encoded_state):
        cnn_x, tab_x = encoded_state[0], encoded_state[1]
        cnn_y, tab_y = self.cnn(cnn_x).squeeze(), self.tab(tab_x).squeeze()
        x = torch.cat([cnn_y, tab_y], dim=-1)
        x = self.trunk(x)
        return (
            self.mp_head(x),    # move, place
            self.p0_head(x),    # 0-9
            self.p1_head(x),    # 0-9
            self.or_head(x),    # vertical, horizontal (automatically masked when 'move' is selected (i.e. wont affect backprop))
        )

# ----------------------------------------------------------------------------------------------------------------------------------------- #

class Standard_Replay_Buffer():
    def __init__(self, turn, capacity=10000):
        self.capacity = capacity
        self.turn = turn
        self.current = None
        self.discount = 0.99

        self.reset_buffer()

    def push(self, experience):
        self.buffer.append(experience)
    
    def reset_buffer(self):
        self.current = None
        self.buffer = deque(maxlen=self.capacity)

    def recalculate_reward(self, rewards):
        length = len(rewards)
        rewards = torch.FloatTensor(rewards)
        G_t = torch.zeros(rewards.shape)
        for i in range(-2,-length-1,-1):
            G_t[i] += rewards[i] + self.discount * rewards[i+1]
        return G_t

    def sample(self):
        states, actions, masks, rewards = zip(*self.buffer)
        mw_s, p0_s, p1_s, or_s = zip(*actions)
        actions = (torch.tensor(mw_s),torch.tensor(p0_s),torch.tensor(p1_s),torch.tensor(or_s))
        mw_m, p0_m, p1_m, or_m = zip(*masks)
        masks = (mw_m, p0_m, p1_m, or_m)
        G_t = self.recalculate_reward(rewards)
        G_t = nn.functional.normalize(G_t, dim=0)

        return (
            states,
            actions,
            masks,
            G_t,
        )

def update_replay(env, replay, iterr) -> None:
    """
    Updates the Replay Buffer. The next_state is the state in which the agent can take its next turn again

    Args:
        env: The environment in which to execute the action
        replay: The replay buffer to store the transition
    """
    if replay.current == None:
        return
    next_state = clean_state(env.game.get_state())
    #selff, opponent = distance(env, replay.turn), distance(env, (replay.turn + 1) % 2)
    win = next_state["winner"]

    if win == None:
        #reward = (selff + opponent) / 2 - selff - 0.25
        reward = -0.01 * iterr #- (selff - opponent) * 0.02
    else:
        #reward = 1.01 - (0.0 if win == replay.turn else 1.0) * 0.01 * iterr
        reward = (2.01 if win == replay.turn else 1.01) * ((25 - iterr) / 20) ** 3
        #reward = (1.01 if win == replay.turn else 0.99) * (((100 - iterr) / 60) ** 2)
    
    reward = torch.tensor([reward])
    experience = replay.current + (reward,)
    replay.push(experience)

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
    encoded_state = (board, torch.tensor(stats, dtype=torch.float32))

    return encoded_state

# ----------------------------------------------------------------------------------------------------------------------------------------- #

def masking(logit, masks):
    masks = list(masks)
    masks = torch.BoolTensor(masks)
    masked_logit = torch.masked_fill(logit, masks, -1e9)
    return masked_logit

def log_prob(agent, states, actions, masks):
    states = [(encode(state)) for state in states]
    boards, stats = zip(*states)
    boards, stats = list(boards), list(stats)
    logits_mw, logits_p0, logits_p1, logits_or = agent((torch.stack(boards,0),torch.stack(stats,0)))
    act_mw, act_p0, act_p1, act_or = actions
    masked_mw, masked_p0, masked_p1, masked_or = masks
    masked_mw, masked_p0, masked_p1, masked_or = masking(logits_mw, masked_mw), masking(logits_p0, masked_p0), masking(logits_p1, masked_p1), masking(logits_or, masked_or)
    log_probs = (
        torch.gather(torch.log_softmax(masked_mw, -1), -1, act_mw.reshape((-1,1))) + 
        torch.gather(torch.log_softmax(masked_p0, -1), -1, act_p0.reshape((-1,1))) + 
        torch.gather(torch.log_softmax(masked_p1, -1), -1, act_p1.reshape((-1,1))) + 
        torch.gather(torch.log_softmax(masked_or, -1), -1, act_or.reshape((-1,1)))
    )
    return log_probs

# ----------------------------------------------------------------------------------------------------------------------------------------- #

def create_mask(action_idx, legal):
    _mw = [True,True]
    for action in legal:
        if any(_mw):
            if action[0] == "move":
                _mw[0] = False
            else:
                _mw[1] = False
        else:
            break
    act_mw = "move" if action_idx[0] == 0 else "wall"

    _p0 = [True]*9
    for action in legal:
        if any(_p0):
            if action[0] == act_mw:
                if _p0[action[1]]:
                    _p0[action[1]] = False
        else:
            break
    select_p0 = action_idx[1]

    _p1 = [True]*9
    for action in legal:
        if any(_p1):
            if action[0:2] == (act_mw,select_p0):
                if _p1[action[2]]:
                    _p1[action[2]] = False
        else:
            break
    select_p1 = action_idx[2]

    _or = [True,True]
    if act_mw == "wall":
        for action in legal:
            if any(_or):
                if action[0:3] == (act_mw,select_p0,select_p1):
                    if action[3] == "v":
                        _or[0] = False
                    else:
                        _or[1] = False
            else:
                break

    mask = (_mw, _p0, _p1, _or)
    return mask

def action_selection(agent, env, mode="stochastic", epsilon=0.1):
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
    if mode == "epsilon_greedy" and np.random.rand() < epsilon:
        action_idx = np.random.choice(legal)
        return action_idx, create_mask(action_idx, legal)

    logits_mw, logits_p0, logits_p1, logits_or = agent(encode(state))
    selected_action_idx, mask = multi_head_select(legal, logits_mw, logits_p0, logits_p1, logits_or, mode)
    return selected_action_idx, mask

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
    _mw = [True,True]
    for action in legal:
        if any(_mw):
            if action[0] == "move":
                _mw[0] = False
            else:
                _mw[1] = False
        else:
            break
    masked_mw = masking(logits_mw, _mw)
    select_mw = torch.multinomial(torch.softmax(masked_mw, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(torch.softmax(masked_mw, dim=0)).item()
    act_mw = "move" if select_mw == 0 else "wall"

    _p0 = [True]*9
    for action in legal:
        if any(_p0):
            if action[0] == act_mw:
                if _p0[action[1]]:
                    _p0[action[1]] = False
        else:
            break
    masked_p0 = masking(logits_p0, _p0)
    select_p0 = torch.multinomial(torch.softmax(masked_p0, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(torch.softmax(masked_p0, dim=0)).item()

    _p1 = [True]*9
    for action in legal:
        if any(_p1):
            if action[0:2] == (act_mw,select_p0):
                if _p1[action[2]]:
                    _p1[action[2]] = False
        else:
            break
    masked_p1 = masking(logits_p1, _p1)
    select_p1 = torch.multinomial(torch.softmax(masked_p1, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(torch.softmax(masked_p1, dim=0)).item()

    _or = [True,True]
    if act_mw == "wall":
        for action in legal:
            if any(_or):
                if action[0:3] == (act_mw,select_p0,select_p1):
                    if action[3] == "v":
                        _or[0] = False
                    else:
                        _or[1] = False
            else:
                break
    masked_or = masking(logits_or, _or)
    select_or = torch.multinomial(torch.softmax(masked_or, dim=0), num_samples=1).item() if mode == "stochastic" else torch.argmax(torch.softmax(masked_or, dim=0)).item()
    act_or = "v" if select_or == 0 else "h"

    action = (act_mw, select_p0, select_p1, act_or)
    action = action[0:3] if action[0] == "move" else action

    action_idx = torch.IntTensor([select_mw, select_p0, select_p1, select_or])
    mask = (_mw, _p0, _p1, _or)
    msk = (masked_mw, masked_p0, masked_p1, masked_or)
    #return action_idx, action_masked
    return action_idx, mask

# ----------------------------------------------------------------------------------------------------------------------------------------- #

def train_step(agent, replay_buffer, optimizer, entropy_coef=0.22):
    states, actions, masks, G_t = replay_buffer.sample()

    log_probs = log_prob(agent, states, actions, masks)
    entropy = -(torch.exp(log_probs) * log_probs).sum()
    loss = -torch.mean(log_probs * G_t) - entropy_coef * entropy # Minimize Loss (i.e. higher magnitude negative values): L = -J = -E(log \pi * G)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss, entropy, G_t.sum()

def training(agent_1, agent_2, replay_1, replay_2, env, num_episodes: int=300, num_iterations: int=150, mode="stochastic"):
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
    """
    tot_iter = []
    loss_1, loss_2 = [], []
    entropy_1, entropy_2 = [], []
    G_t_sum_1, G_t_sum_2 = [], []
    missed = 0
    optim_1 = torch.optim.Adam(agent_1.parameters(),lr=0.005)
    optim_2 = torch.optim.Adam(agent_2.parameters(),lr=0.005)
    torch.nn.utils.clip_grad_norm_(agent_1.parameters(), 1.0)
    torch.nn.utils.clip_grad_norm_(agent_2.parameters(), 1.0)
    for episode in tqdm(range(0, num_episodes)):
        env.game.reset()
        for iteration in range(0, num_iterations):
            if env.game.get_state()["turn"] == 0:
                state = clean_state(env.game.get_state())
                action, mask = action_selection(agent_1, env, mode)
                replay_1.current = (state, action, mask)
                action_execution(env, action)
                update_replay(env, replay_2, iteration)

            if env.game.get_state()["winner"] != None:
                update_replay(env, replay_1, iteration)
                replay_1.current = (clean_state(env.game.get_state()), None, None)
                break
            try:
                distance(env, replay_1.turn)
            except Exception as err:
                tqdm.write("stop")
                update_replay(env, replay_1, num_iterations)
                break
            
            if env.game.get_state()["turn"] == 1:
                state = clean_state(env.game.get_state())
                action, mask = action_selection(agent_2, env, mode)
                replay_2.current = (state, action, mask)
                action_execution(env, action)
                update_replay(env, replay_1, iteration)

            if env.game.get_state()["winner"] != None:
                update_replay(env, replay_2, iteration)
                replay_2.current = (clean_state(env.game.get_state()), None, None)
                break
            try:
                distance(env, replay_2.turn)
            except Exception as err:
                tqdm.write("stop")
                update_replay(env, replay_2, num_iterations)
                break
        
        if iteration < num_iterations-1:
            loss, entropy, G_t_sum = train_step(agent_1, replay_1, optim_1)
            loss_1.append(loss)
            G_t_sum_1.append(G_t_sum)
            entropy_1.append(entropy)

            loss, entropy, G_t_sum = train_step(agent_2, replay_2, optim_2)
            loss_2.append(loss)
            G_t_sum_2.append(G_t_sum)
            entropy_2.append(entropy)

            tot_iter.append(iteration)
            tqdm.write(f"{episode}, {iteration}, {loss_1[-1]}, {loss_2[-1]}, {entropy_1[-1]}, {entropy_2[-1]}, {len(replay_1.buffer)}, {len(replay_2.buffer)}, {G_t_sum_1[-1]}, {G_t_sum_2[-1]}")
        else:
            missed += 1
        replay_1.reset_buffer()
        replay_2.reset_buffer()
    print(tot_iter, missed)
    print(sum(map((lambda x: x <= 40),tot_iter[:(num_episodes // 2)])),sum(map((lambda x: x <= 40),tot_iter[(num_episodes // 2):])))
    print(sum(map((lambda x: x <= 80),tot_iter)))
    print(sum(map((lambda x: x <= 50),tot_iter)))
    print(sum(map((lambda x: x <= 20),tot_iter)))

def testing(agent_1, agent_2, env, num_episodes=100, num_iterations=100):
    env.reset()
    for episode in tqdm(range(1, num_episodes + 1)):
        for iteration in range(1, num_iterations + 1):
            action,_ = action_selection(agent_1, env, "stochastic")
            action_execution(env, action)

            if env.game.get_state()["winner"] != None:
                break

            action,_ = action_selection(agent_2, env, "stochastic")
            action_execution(env, action)

            if env.game.get_state()["winner"] != None:
                break

def sanity_check(agent_1, agent_2, replay_1, replay_2, env, num_episodes: int=300, num_iterations: int=100):
    tot_iter = []
    loss_1, loss_2 = [], []
    entropy_1, entropy_2 = [], []
    optim_1 = torch.optim.Adam(agent_1.parameters(),lr=0.001)
    optim_2 = torch.optim.Adam(agent_2.parameters(),lr=0.001)
    torch.nn.utils.clip_grad_norm_(agent_1.parameters(), 1.0)
    torch.nn.utils.clip_grad_norm_(agent_2.parameters(), 1.0)
    env.game.reset()
    for iteration in tqdm(range(num_iterations)):
        state = clean_state(env.game.get_state())
        action, mask = action_selection(agent_1, env, mode="epsilon_greedy")
        replay_1.current = (state, action, mask)
        action_execution(env, action)
        update_replay(env, replay_2, iteration)

        if env.game.get_state()["winner"] != None:
            update_replay(env, replay_1, iteration)
            replay_1.current = (clean_state(env.game.get_state()), None, None)
            break
        
        state = clean_state(env.game.get_state())
        action, mask = action_selection(agent_2, env, mode="epsilon_greedy")
        replay_2.current = (state, action, mask)
        action_execution(env, action)
        update_replay(env, replay_1, iteration)

        if env.game.get_state()["winner"] != None:
            update_replay(env, replay_2, iteration)
            replay_2.current = (clean_state(env.game.get_state()), None, None)
            break

    for episode in tqdm(range(0, num_episodes)):
        loss, entropy, G_t_sum = train_step(agent_1, replay_1, optim_1)
        loss_1.append(loss)
        entropy_1.append(entropy)

        loss, entropy, G_t_sum = train_step(agent_2, replay_2, optim_2)
        loss_2.append(loss)
        entropy_2.append(entropy)

        tot_iter.append(iteration)
        tqdm.write(f"{iteration}, {loss_1[-1]}, {loss_2[-1]}, {entropy_1[-1]}, {entropy_2[-1]}, {len(replay_1.buffer)}, {len(replay_2.buffer)}")
