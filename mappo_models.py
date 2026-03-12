import torch
import torch.nn as nn
from torch.distributions import Categorical

class MAPPO_Actor(nn.Module):
    """
    Decentralized Actor Network for MAPPO CTDE Framework.
    Processes individual agent local observations (appended with one-hot agent IDs)
    and utilizes Action Masking to prune invalid collision-bound actions.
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
        
    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor, action: torch.Tensor = None):
        """
        Forward pass with Action Masking support.
        
        Args:
            obs: Batched local observations appended with one-hot agent IDs.
            action_mask: Boolean/Float tensor (1 for valid, 0 for invalid actions).
            action: Optional existing action to evaluate log probabilities.
            
        Returns:
            action, log_prob, entropy
        """
        features = self.net(obs)
        logits = self.action_head(features)
        
        # Action Masking: Replace masked out invalid logits with -1e10 to zero out probability
        masked_logits = logits.masked_fill(action_mask == 0, -1e10)
        
        dist = Categorical(logits=masked_logits)
        
        if action is None:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy


class MAPPO_Critic(nn.Module):
    """
    Centralized Critic Network for MAPPO CTDE Framework.
    Processes the globally concatenated joint observations of ALL agents.
    Outputs a singular scalar expected team reward configuration: V(s_joint).
    """
    def __init__(self, joint_input_dim: int):
        super(MAPPO_Critic, self).__init__()
        # Centralized critic needs to process a larger concatenated joint-state
        self.net = nn.Sequential(
            nn.Linear(joint_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, joint_obs: torch.Tensor):
        return self.net(joint_obs)
