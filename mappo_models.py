import torch
import torch.nn as nn
from torch.distributions import Categorical

class MAPPO_Actor(nn.Module):
    """
    Decentralized Actor for MAPPO.
    Processes local observations with one-hot agent IDs.
    """
    def __init__(self, input_dim: int, action_dim: int):
        super(MAPPO_Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.action_head = nn.Linear(128, action_dim)

    def forward(self, obs: torch.Tensor, action: torch.Tensor = None):
        features = self.net(obs)
        logits = self.action_head(features)
        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy


class MAPPO_Critic(nn.Module):
    """
    Centralized Critic for MAPPO.
    Takes the concatenated global joint observations of all agents.
    """
    def __init__(self, joint_input_dim: int):
        super(MAPPO_Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(joint_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, joint_obs: torch.Tensor):
        return self.net(joint_obs)
