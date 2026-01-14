import torch
import torch.nn as nn
from torch.distributions import Categorical

class ActorCriticNetwork(nn.Module):
    """
    Standard, discrete Actor-Critic network tailored for decentralized multi-agent settings.
    """
    def __init__(self, input_dim: int, action_dim: int):
        super(ActorCriticNetwork, self).__init__()
        
        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Actor head for Categorical action distribution logits
        self.actor_head = nn.Linear(128, action_dim)
        
        # Critic head for state value estimate
        self.critic_head = nn.Linear(128, 1)
        
    def forward(self, obs: torch.Tensor, action: torch.Tensor = None):
        """
        Forward pass handling both action sampling and evaluating existing actions.
        
        Args:
            obs: Observation tensor of shape (batch_size, input_dim).
            action: Optional action tensor for evaluation. If None, samples an action.
            
        Returns:
            action: Sampled action (if action was None) or provided action.
            log_prob: Log probability of the action.
            entropy: Distribution entropy.
            value: Scalar state value estimate.
        """
        # Shared representations
        features = self.shared_net(obs)
        
        # Actor
        logits = self.actor_head(features)
        dist = Categorical(logits=logits)
        
        if action is None:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        # Critic
        value = self.critic_head(features)
        
        return action, log_prob, entropy, value
