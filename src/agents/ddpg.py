import torch
from torch import nn
from collections import deque
import random
from new_env_board import NewBoard
import torch.nn.functional as F
import copy
from datetime import datetime
import subprocess
import os
import sqlite3

# dev
from quoridor_sim.quoridor_env import QuoridorEnv
from visual import draw_board
import matplotlib.pyplot as plt
"""
to do: add sqlite logging and plt visuals for report

run line: "python -m src.agents.ddpg" from top level directory "RL-project"

"""


"""
stuff i thought about written down so i dont forget

ddpg for continuous outputs
no continuous action to take here
move or wall and coordinates

how to map a continuous value to a certain action
if mapped
81 - move 8 8
82 - wall 0 0
similar values very different result
proximity in output not comparable to proximity in action

could reshape the output layer to (1, 209) where values map to a confidence in action x
in this case the learned weights mean the proximity between (1, 81) and (1, 82) are not associated as similar actions
"""

class DDPGReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, mask, action, reward, next_state, next_mask, done):
        self.buffer.append(
            (state, mask, action, reward, next_state, next_mask, done)
        )

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, mask, actions, rewards, next_states, next_mask, done = zip(*batch)

        return (
            torch.stack(states),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(actions),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(next_mask, dtype=torch.float32),
            torch.tensor(done, dtype=torch.float32),
        )

    def length(self):
        return len(self.buffer)
    
    def count(self):
        counts = torch.zeros(243)

        for sample in self.buffer:
            counts[sample[1].item()] += 1

        return counts


class Actor:
    def __init__(self):
        self.mlp = nn.Sequential( # 7,9,9 flattened to 567
            nn.Linear(567, 340),
            nn.ReLU(),
            nn.Linear(340, 256),
            nn.ReLU(),
            nn.Linear(256, 209),
        )

    def forward_pass(self, encoded_state):
        return self.mlp(encoded_state)


class Critic:
    def __init__(self):
        self.mlp = nn.Sequential( # 6,9,9 flattened
            nn.Linear(776, 500),
            nn.ReLU(),
            nn.Linear(500, 250),
            nn.ReLU(),
            nn.Linear(250, 1),
        )

    def forward_pass(self, encoded_state_actions):
        return self.mlp(encoded_state_actions)


class DDPG:
    def __init__(self, buffer_size=100000, game_move_limit=40, batch_size=32, actor_lr=1e-4, critic_lr=1e-3, target_tau=0.005, discount_factor=0.99, epsilon=0.1):
        # Buffer
        self.buffer_size = buffer_size
        self.buffer = DDPGReplayBuffer(capacity=self.buffer_size)
        self.batch_size = batch_size

        # General
        self.soft = nn.Softmax(dim=1)
        self.all_actions = self.generate_actions()
        response = subprocess.run(["git", "rev-parse", "--show-toplevel"], stdout=subprocess.PIPE, text=True)
        if response.returncode != 0:
            self.path = None
        else:
            self.top_level = response.stdout.strip()
            self.path = os.path.join(self.top_level, "ddpg_networks")

        # Training
        self.game_move_limit = game_move_limit
        self.target_tau = target_tau
        self.discount_factor = discount_factor
        self.epsilon = epsilon

        # Environment
        self.env = QuoridorEnv()
        self.env.reset()
        self.starting_walls = 10

        newboard = NewBoard(self.env.game.board_size)
        self.env.game.board = newboard
        self.env.reset()

        # Networks
        self.actor = Actor()
        self.actor_optim = torch.optim.Adam(self.actor.mlp.parameters(), lr=actor_lr)
        self.target_actor = copy.deepcopy(self.actor)

        self.critic = Critic()
        self.critic_optim = torch.optim.Adam(self.critic.mlp.parameters(), lr=critic_lr)
        self.target_critic = copy.deepcopy(self.critic)

    def generate_actions(self):
        # designating all possible actions
        all_moves = [('move', i, j) for i in range(0, 9) for j in range(0, 9)]
        all_vwalls = [('wall', i, j, 'v') for i in range(0, 8) for j in range(0, 8)]
        all_hwalls = [('wall', i, j, 'h') for i in range(0, 8) for j in range(0, 8)]
        all_actions = all_moves + all_vwalls + all_hwalls

        return all_actions
    
    def encode(self, state: dict, starting_walls: int = 10) -> torch.Tensor:
        """
        Encodes the state dict, provided by `env.game.get_state() -> state: dict`, into a torch tensor as input for the models

        Args:
            state (dict): State of the environment
            starting_walls (int): Number of walls each player starts with
        Returns:
            torch.Tensor: Of size 243
            torch.Tensor: Of shape (7, 9, 9), representing the encoded state
        Courtesy of:
            rabbitCat04
        """
        board = torch.zeros((6,9,9), dtype=torch.float32)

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

        turn_tensor = torch.full((1, 9, 9), float(state["turn"]))
        board = torch.cat((board, turn_tensor)).reshape(1, 567)

        return board

    def process_output(self, q_values, legal_mask):
        """
        Args:
            env (QuoridorEnv) : board environment
            q_values (torch.Tensor) : (1, 209) shape tensor model output corresponding to Q values for each possible action
        Returns:
            action : tuple of top action can be performed with env.game.step(action)
        """
        try:
            q_values = q_values.squeeze(0).tolist()
            assert len(q_values) == 209, f"Decode received {len(q_values)} Q values"
        except Exception as err:
            print(f"Error in decoding: {err}")

        actions = self.all_actions

        action_values = list(zip(q_values, actions)) # linking output Q values with corresponding actions
        legal_action_values = [action_values[n] for n in range(len(actions)) if legal_mask[n]] # filtering out illegal moves
        
        sorted_legal_action_values = sorted(legal_action_values, key=lambda p: p[0], reverse=True) # sorting by q value

        action = sorted_legal_action_values[0][1]
        action_index = actions.index(action)

        return action_index, action

    def calculate_reward(self):
        # currently just +1 for the winning move
        reward = 0

        state = self.env.game.get_state()
        winner = state["winner"]

        if winner is not None:
            reward = 1

        return reward
    
    def get_legal_mask(self):
        legal = self.env.game.legal_moves()

        self.all_actions = self.all_actions
        legal_mask = [True if action in legal else False for action in self.all_actions]

        return legal_mask

    def populate_buffer(self, count):
        for _ in range(count):
            self._game(epsilon=1)

    def _game(self, epsilon):
        self.env.reset()
        for _ in range(self.game_move_limit): # step loop
            state = self.env.game.get_state()
            encoded_state = self.encode(state, self.starting_walls)
            legal_mask = self.get_legal_mask()

            if random.random() < epsilon:
                legal_actions = [self.all_actions[n] for n in range(len(self.all_actions)) if legal_mask[n]]
                action = random.choice(legal_actions)
                action_index = self.all_actions.index(action)
            else:
                output = self.actor.forward_pass(encoded_state)
                action_index, action = self.process_output(output, legal_mask)

            self.env.game.step(action)

            next_state = self.env.game.get_state()
            next_encoded_state = self.encode(next_state, self.starting_walls)
            next_legal_mask = self.get_legal_mask()

            reward = self.calculate_reward()
            end = True if next_state["winner"] is not None else False
            
            self.buffer.push(encoded_state.squeeze(0), legal_mask, action_index, reward, next_encoded_state.squeeze(0), next_legal_mask, end)
            
            if self.env.game.get_state()["winner"] is not None:
                break

    def train_actor(self, batch):
        batch_states = batch[0]
        batch_legal_mask = batch[1].bool()

        batch_output = self.actor.mlp(batch_states)
        batch_action_indices = batch_output.masked_fill(~batch_legal_mask, -1e9)
        onehots = F.gumbel_softmax(batch_action_indices, hard=True)

        critic_input = torch.cat((batch_states, onehots), dim=1)
        q_guesses = self.critic.forward_pass(critic_input).flatten()

        loss = -q_guesses.mean()
        print(f"actor loss: {loss}")
        self.actor_optim.zero_grad()
        loss.backward()
        self.actor_optim.step()

    def train_critic(self, batch):
        
        batch_states = batch[0]
        batch_rewards = batch[3]

        batch_action_indices = batch[2]
        onehots = F.one_hot(batch_action_indices, num_classes=209).float()

        critic_input = torch.cat((batch_states, onehots), dim=1)
        q_guesses = self.critic.forward_pass(critic_input).flatten()


        batch_next_states = batch[4]
        batch_next_legal_mask = batch[5].bool()
        batch_dones = batch[6]

        with torch.no_grad():
            batch_next_qs = self.target_actor.mlp(batch_next_states)
            batch_next_action_legal = batch_next_qs.masked_fill(~batch_next_legal_mask, -1e9)
            batch_next_action_indices = torch.argmax(batch_next_action_legal, dim=1)
            batch_next_onehots = F.one_hot(batch_next_action_indices, num_classes=209).float()
            
            batch_next_critic_input = torch.cat((batch_next_states, batch_next_onehots), dim=1)
            batch_next_critic_output = self.target_critic.mlp(batch_next_critic_input).flatten()

            y = batch_rewards - self.discount_factor * (1 - batch_dones) * batch_next_critic_output

        loss = F.mse_loss(q_guesses, y)
        print(f"critic loss: {loss.item()}")
        self.critic_optim.zero_grad()
        loss.backward()
        self.critic_optim.step()

    def train_targets(self):
        with torch.no_grad():
            actor_wb = self.actor.mlp.parameters()
            target_actor_wb = self.target_actor.mlp.parameters()
            for normal, target in zip(actor_wb, target_actor_wb):
                target += self.target_tau * (normal - target)

            critic_wb = self.critic.mlp.parameters()
            target_critic_wb = self.target_critic.mlp.parameters()
            for normal, target in zip(critic_wb, target_critic_wb):
                target += self.target_tau * (normal - target)

    def mainloop(self, iterations=40):
        for iteration in range(1, iterations + 1):
            print(f"Iteration: {iteration}")
            self._game(epsilon=self.epsilon)
            for _ in range(50):
                batch = list(self.buffer.sample(self.batch_size))
                self.train_critic(batch)
                self.train_actor(batch)
                self.train_targets()

    def save_networks(self):
        if self.path is None:
            print("could not find top level directory, cannot save networks")
        else:
            d_path = os.path.join(self.path, datetime.now().strftime("%d-%m-%y_%H-%M"))
            os.makedirs(d_path, exist_ok=True)
            torch.save({
                "actor": self.actor.mlp.state_dict(),
                "critic": self.critic.mlp.state_dict(),
                "target_actor": self.target_actor.mlp.state_dict(),
                "target_critic": self.target_critic.mlp.state_dict(),
                "actor_optim": self.actor_optim.state_dict(),
                "critic_optim": self.critic_optim.state_dict()
            }, os.path.join(d_path, "networks"))


    def load_networks(self, network_datetime: str):
        """
        network_datetime parameter format: "dd-mm-yy_hh-mm"
        """
        if self.path is None:
            print("could not find top level directory, cannot load networks")
        else:
            if network_datetime:
                d_path = os.path.join(self.path, network_datetime)
                networks_file = os.path.join(d_path, "networks")
                if os.path.exists(networks_file):
                    network_data = torch.load(networks_file)
                    self.actor.mlp.load_state_dict(network_data["actor"])
                    self.critic.mlp.load_state_dict(network_data["critic"])
                    self.target_actor.mlp.load_state_dict(network_data["target_actor"])
                    self.target_critic.mlp.load_state_dict(network_data["target_critic"])
                    self.actor_optim.load_state_dict(network_data["actor_optim"])
                    self.critic_optim.load_state_dict(network_data["critic_optim"])
                else:
                    print(f"could not find saved network file: {networks_file}")
                    print("cannot load networks")
            else:
                print(f"invalid saved network directory: {network_datetime}")
                print("cannot load networks")

    def draw(self):
        draw_board(self.env.game.get_state())

ddpg = DDPG(buffer_size=100000, game_move_limit=200, batch_size=32, actor_lr=1e-4, critic_lr=1e-3, target_tau=0.005, discount_factor=0.99, epsilon=0.1)

ddpg.populate_buffer(600)
buffer = ddpg.buffer.buffer
print(f"wins in buffer: {sum(transition[3] for transition in buffer)}")

ddpg.mainloop(iterations=600)
ddpg.save_networks()