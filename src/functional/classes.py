# ... Other Imported Libraries

############################################################################################################################################################

class Standard_Replay_Buffer():
    def __init__(self):
        return NotImplementedError

class Prioritized_Replay_Buffer():
    """
    It is to the member's (whoever is writing this part) discretion as to whether to write the Prioritzed Replay Buffer class or not. It is optional.
    """
    def __init__(self):
        return NotImplementedError

class Base_Agent(nn.Module):
    def __init__(self):
        super(Base_Agent, self).__init__()
        return NotImplementedError

    def forward(self, state):
        return NotImplementedError