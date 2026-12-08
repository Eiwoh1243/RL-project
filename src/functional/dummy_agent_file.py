from classes import Base_Agent, Standard_Replay_Buffer, Prioritized_Replay_Buffer
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
# ... Other Imported Libraries

############################################################################################################################################################

# If you are writing your own agent class, just copy this entire file, then change stuff from it (to keep the formatting the same/similar)

def train_step(agent, replay_buffer, batch_size=32):
    ## DUMMY train_step FUNCTION. DO NOT WRITE.
    return NotImplementedError

class DummyAgent(Base_Agent):
    ## DUMMY AGENT CLASS. DO NOT WRITE. BUT USE THE CNN ARCHITECTURE PROVIDED BELOW.
    def __init__(self):
        """
        Courtesy of:
            rabbitCat04
        """
        super(DummyAgent, self).__init__()
        self.turn = turn
        self.cnn = nn.Sequential(
            nn.Conv2d(6,32,kernel_size=3,stride=1,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,16,kernel_size=2,stride=1,padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

    def forward(self, state):
        return NotImplementedError