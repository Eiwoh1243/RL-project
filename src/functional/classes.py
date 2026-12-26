from collections import deque
import random
import torch
# ... Other Imported Libraries

############################################################################################################################################################

class Standard_Replay_Buffer():
    def __init__(self, turn, capacity=100000):
        self.buffer = deque(maxlen=capacity)
        self.turn = turn
        self.current = None

    def push(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            states,
            torch.stack(actions).squeeze(),
            torch.stack(rewards),
            next_states,
            torch.stack(dones),
        )

class Prioritized_Replay_Buffer():
    """
    It is to the member's (whoever is writing this part) discretion as to whether to write the Prioritzed Replay Buffer class or not. It is optional.
    """
    def __init__(self):
        return NotImplementedError
