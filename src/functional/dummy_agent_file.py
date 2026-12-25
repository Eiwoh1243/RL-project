import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
# ... Other Imported Libraries

############################################################################################################################################################

# If you are writing your own agent class, just copy this entire file, then change stuff from it (to keep the formatting the same/similar)

def train_step(agent, replay_buffer, optimizer, batch_size=32):
    return NotImplementedError
    agent.train()
    batch = replay_buffer.sample(1000)
    ## Method-Specific Loss Calculation and Update
    loss.backward()
    optimizer.step()

class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.Conv2d(2,32,kernel_size=2,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,64,kernel_size=2,padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            
        )
        self.net2 = nn.Sequential(
            nn.Linear(64,64),
            nn.ReLU(),
        )

    def forward(self, state):
        return self.net2(torch.flatten(self.net1(state)))

class TabularEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6,32),
            nn.ReLU(),
            nn.Linear(32,64),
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
            nn.Linear(64+64,32),
            nn.ReLU(),
            nn.Linear(32,32),
            nn.ReLU(),
        )
        self.mp_head = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,2),
            nn.ReLU(),
        )
        self.p0_head = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,9),
            nn.ReLU(),
        )
        self.p1_head = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,9),
            nn.ReLU(),
        )
        self.or_head = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,2),
            nn.ReLU(),
        )

    def forward(self, encoded_state):
        cnn_x, tab_x = encoded_state["board"], encoded_state["stats"]
        x = torch.cat([self.cnn(cnn_x),self.tab(tab_x)], dim=-1)
        x = self.trunk(x)
        return (
            self.mp_head(x),    # move, place
            self.p0_head(x),    # 0-9
            self.p1_head(x),    # 0-9
            self.or_head(x),    # vertical, horizontal (automatically masked when 'move' is selected (i.e. wont affect backprop))
        )

