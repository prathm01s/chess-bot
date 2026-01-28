import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from models import ActorCriticNetwork

class MultiAgentRolloutBuffer:
    """
    Storage class to hold transitions separately for each individual agent.
    Fixed trajectory length (num_steps).
    """
    def __init__(self, num_agents: int, num_steps: int, obs_dim: int):
        self.num_agents = num_agents
        self.num_steps = num_steps
        
        # We record separate transitions for each individual agent to preserve
        # the decentralized framework.
        self.observations = [np.zeros((num_steps, obs_dim), dtype=np.float32) for _ in range(num_agents)]
        self.actions = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.log_probs = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.rewards = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.values = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.terminals = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        
        self.step = 0
        
    def store(self, obs: list, actions: list, log_probs: list, rewards: list, values: list, terminals: list):
        """
        Stores a single transition across all agents.
        """
        for i in range(self.num_agents):
            self.observations[i][self.step] = obs[i]
            self.actions[i][self.step] = actions[i]
            self.log_probs[i][self.step] = log_probs[i]
            self.rewards[i][self.step] = rewards[i]
            self.values[i][self.step] = values[i]
            self.terminals[i][self.step] = terminals[i]
        self.step += 1
        
    def clear(self):
        """Resets step counter to start a new rollout."""
        self.step = 0

class IPPOTrainer:
    """
    Independent PPO (IPPO) Trainer Class.
    Initializes separate instances of ActorCriticNetworks and optimizers.
    """
    def __init__(self, num_agents: int, obs_dim: int, action_dim: int, 
                 lr: float = 3e-4, gamma: float = 0.99, gae_lambda: float = 0.95, 
                 clip_coef: float = 0.2, ent_coef: float = 0.01):
        self.num_agents = num_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Separate actor-critic networks and optimizers for each agent
        self.networks = [ActorCriticNetwork(obs_dim, action_dim).to(self.device) for _ in range(num_agents)]
        self.optimizers = [optim.Adam(net.parameters(), lr=lr) for net in self.networks]
        
    def compute_gae(self, rewards, values, terminals, next_value, next_done):
        """
        Implements Generalized Advantage Estimation (GAE).
        """
        num_steps = len(rewards)
        advantages = np.zeros_like(rewards)
        lastgaelam = 0
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - terminals[t+1]
                nextvalues = values[t+1]
            delta = rewards[t] + self.gamma * nextvalues * nextnonterminal - values[t]
            advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
        returns = advantages + values
        return advantages, returns
        
    def update(self, buffer: MultiAgentRolloutBuffer, next_obs: list, next_done: bool, num_epochs: int = 4):
        """
        Runs updates over multiple mini-batches (for simplicity, using full batch per epoch).
        """
        agent_actor_losses = []
        agent_critic_losses = []
        
        for agent_idx in range(self.num_agents):
            net = self.networks[agent_idx]
            optimizer = self.optimizers[agent_idx]
            
            # Fetch data for this specific agent (T length array)
            b_obs = torch.tensor(buffer.observations[agent_idx], dtype=torch.float32).to(self.device)
            b_actions = torch.tensor(buffer.actions[agent_idx], dtype=torch.float32).to(self.device)
            b_log_probs = torch.tensor(buffer.log_probs[agent_idx], dtype=torch.float32).to(self.device)
            b_rewards = buffer.rewards[agent_idx]
            b_values = buffer.values[agent_idx]
            b_terminals = buffer.terminals[agent_idx]
            
            # Calculate next value for GAE
            with torch.no_grad():
                next_obs_tensor = torch.tensor(next_obs[agent_idx], dtype=torch.float32).unsqueeze(0).to(self.device)
                _, _, _, next_val = net(next_obs_tensor)
                next_val = next_val.squeeze(0).cpu().numpy()[0]
                
            advantages, returns = self.compute_gae(b_rewards, b_values, b_terminals, next_val, next_done)
            
            b_advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
            b_returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
            
            # Normalize advantages
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
            
            for epoch in range(num_epochs):
                _, new_log_probs, entropy, new_values = net(b_obs, b_actions)
                new_values = new_values.squeeze(-1)
                
                # Standard PPO clipped objective
                ratio = torch.exp(new_log_probs - b_log_probs)
                pg_loss1 = b_advantages * ratio
                pg_loss2 = b_advantages * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = -torch.min(pg_loss1, pg_loss2).mean()
                
                # Critic value loss (MSE)
                v_loss = nn.MSELoss()(new_values, b_returns)
                
                # Entropy bonus to encourage exploration
                entropy_loss = entropy.mean()
                
                # Total loss
                loss = pg_loss - self.ent_coef * entropy_loss + 0.5 * v_loss
                
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                
            agent_actor_losses.append(pg_loss.item())
            agent_critic_losses.append(v_loss.item())
            
        return np.mean(agent_actor_losses), np.mean(agent_critic_losses)

def main():
    # Instantiate the standard RWARE environment, wrapped with the analytics wrapper
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    # Extract dimensions from the gymnasium.spaces.Tuple space
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]  # Flat 1D feature arrays per agent
    action_dim = env.action_space[0].n
    
    num_steps = 128
    num_iterations = 50
    
    buffer = MultiAgentRolloutBuffer(num_agents, num_steps, obs_dim)
    trainer = IPPOTrainer(num_agents, obs_dim, action_dim)
    
    obs, info = env.reset()
    done = False
    
    print(f"{'Iter':>5} | {'Mean Rollout Reward':>20} | {'Actor Loss':>12} | {'Critic Loss':>12} | {'Collisions':>12} | {'Deadlocks':>10}")
    print("-" * 85)
    
    # Run the training loop for 50 iterations
    for iteration in range(1, num_iterations + 1):
        for step in range(num_steps):
            actions = []
            log_probs = []
            values = []
            
            with torch.no_grad():
                for i in range(num_agents):
                    obs_t = torch.tensor(obs[i], dtype=torch.float32).unsqueeze(0).to(trainer.device)
                    action, log_prob, _, value = trainer.networks[i](obs_t)
                    
                    actions.append(action.item())
                    log_probs.append(log_prob.item())
                    values.append(value.item())
            
            # Step the environment
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            
            # Map gymnasium Tuple observations to lists of flat arrays
            buffer.store(obs, actions, log_probs, rewards, values, [float(done)] * num_agents)
            
            obs = next_obs
            
            if done:
                obs, info = env.reset()
                done = False
        
        # Update network weights over multiple mini-batches (epochs)
        actor_loss, critic_loss = trainer.update(buffer, obs, float(done))
        
        # Retrieve analytics from the final step of the rollout
        collisions = info.get('total_collisions', 0)
        deadlocks = info.get('current_deadlocks', 0)
        
        # Calculate sum of rewards collected across the trajectory for all agents
        trajectory_reward = sum([np.sum(buffer.rewards[i]) for i in range(num_agents)])
        
        # Print diagnostic metrics
        print(f"{iteration:5d} | {trajectory_reward:20.2f} | {actor_loss:12.4f} | {critic_loss:12.4f} | {collisions:12d} | {deadlocks:10d}")
        
        # Clear buffer for the next iteration
        buffer.clear()

if __name__ == '__main__':
    main()
