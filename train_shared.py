import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from models import ActorCriticNetwork
from ppo_agent import MultiAgentRolloutBuffer

def get_augmented_obs(obs_list, num_agents):
    """
    Takes a list of raw observations (one for each agent) and appends a one-hot 
    encoded agent ID to each. Returns a batched PyTorch tensor of shape
    (num_agents, obs_dim + num_agents).
    """
    augmented = []
    for i in range(num_agents):
        # Create one-hot vector for agent i
        one_hot = np.zeros(num_agents, dtype=np.float32)
        one_hot[i] = 1.0
        # Concatenate raw observation with one-hot ID
        aug_obs = np.concatenate([obs_list[i], one_hot])
        augmented.append(aug_obs)
    return torch.tensor(np.array(augmented), dtype=torch.float32)

class SharedIPPOTrainer:
    """
    Parameter-Shared PPO Trainer: uses a single ActorCriticNetwork for all agents,
    with one-hot IDs appended to the observations.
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
        
        # Single shared network for all agents.
        # Input dim is augmented with num_agents for the one-hot encoding
        self.network = ActorCriticNetwork(obs_dim + num_agents, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
    def compute_gae(self, rewards, values, terminals, next_value, next_done):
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
        # Gather data from all agents into single batched lists
        b_obs_list = []
        b_actions_list = []
        b_log_probs_list = []
        b_advantages_list = []
        b_returns_list = []
        
        for agent_idx in range(self.num_agents):
            b_obs = buffer.observations[agent_idx]
            b_actions = buffer.actions[agent_idx]
            b_log_probs = buffer.log_probs[agent_idx]
            b_rewards = buffer.rewards[agent_idx]
            b_values = buffer.values[agent_idx]
            b_terminals = buffer.terminals[agent_idx]
            
            # Augment historical observations for this agent
            one_hot = np.zeros((len(b_obs), self.num_agents), dtype=np.float32)
            one_hot[:, agent_idx] = 1.0
            aug_b_obs = np.concatenate([b_obs, one_hot], axis=-1)
            b_obs_list.append(aug_b_obs)
            
            # Calculate next value
            with torch.no_grad():
                aug_next_obs = np.concatenate([next_obs[agent_idx], np.zeros(self.num_agents, dtype=np.float32)])
                aug_next_obs[len(next_obs[agent_idx]) + agent_idx] = 1.0
                next_obs_tensor = torch.tensor(aug_next_obs, dtype=torch.float32).unsqueeze(0).to(self.device)
                
                _, _, _, next_val = self.network(next_obs_tensor)
                next_val = next_val.squeeze(0).cpu().numpy()[0]
                
            advantages, returns = self.compute_gae(b_rewards, b_values, b_terminals, next_val, next_done)
            b_advantages_list.append(advantages)
            b_returns_list.append(returns)
            b_actions_list.append(b_actions)
            b_log_probs_list.append(b_log_probs)
            
        # Concatenate all agent data along the batch dimension so we train the shared network together
        b_obs_all = torch.tensor(np.concatenate(b_obs_list, axis=0), dtype=torch.float32).to(self.device)
        b_actions_all = torch.tensor(np.concatenate(b_actions_list, axis=0), dtype=torch.float32).to(self.device)
        b_log_probs_all = torch.tensor(np.concatenate(b_log_probs_list, axis=0), dtype=torch.float32).to(self.device)
        b_advantages_all = torch.tensor(np.concatenate(b_advantages_list, axis=0), dtype=torch.float32).to(self.device)
        b_returns_all = torch.tensor(np.concatenate(b_returns_list, axis=0), dtype=torch.float32).to(self.device)
        
        # Normalize advantages across the entire joint batch
        b_advantages_all = (b_advantages_all - b_advantages_all.mean()) / (b_advantages_all.std() + 1e-8)
        
        pg_losses = []
        v_losses = []
        
        for epoch in range(num_epochs):
            _, new_log_probs, entropy, new_values = self.network(b_obs_all, b_actions_all)
            new_values = new_values.squeeze(-1)
            
            ratio = torch.exp(new_log_probs - b_log_probs_all)
            pg_loss1 = b_advantages_all * ratio
            pg_loss2 = b_advantages_all * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
            pg_loss = -torch.min(pg_loss1, pg_loss2).mean()
            
            v_loss = nn.MSELoss()(new_values, b_returns_all)
            entropy_loss = entropy.mean()
            
            loss = pg_loss - self.ent_coef * entropy_loss + 0.5 * v_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()
            
            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            
        return np.mean(pg_losses), np.mean(v_losses)

def main():
    # Initialize TensorBoard Writer safely
    log_dir = "runs/shared_ppo_experiment"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    num_steps = 128
    num_iterations = 50
    
    buffer = MultiAgentRolloutBuffer(num_agents, num_steps, obs_dim)
    trainer = SharedIPPOTrainer(num_agents, obs_dim, action_dim)
    
    os.makedirs("outputs", exist_ok=True)
    best_reward = -float('inf')
    
    obs, info = env.reset()
    done = False
    
    print(f"{'Iter':>5} | {'Mean Rollout Reward':>20} | {'Actor Loss':>12} | {'Critic Loss':>12}")
    print("-" * 55)
    
    for iteration in range(1, num_iterations + 1):
        for step in range(num_steps):
            # Reshaping: batch together agents into a single forward pass
            aug_obs_tensor = get_augmented_obs(obs, num_agents).to(trainer.device)
            
            with torch.no_grad():
                # Forward pass natively processes the batch of agents
                actions_tensor, log_probs_tensor, _, values_tensor = trainer.network(aug_obs_tensor)
                
            actions = actions_tensor.cpu().numpy().tolist()
            log_probs = log_probs_tensor.cpu().numpy().tolist()
            values = values_tensor.squeeze(-1).cpu().numpy().tolist()
            
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            
            buffer.store(obs, actions, log_probs, rewards, values, [float(done)] * num_agents)
            obs = next_obs
            
            if done:
                obs, info = env.reset()
                done = False
                
        actor_loss, critic_loss = trainer.update(buffer, obs, float(done))
        
        # Retrieve logging metrics
        collisions = info.get('total_collisions', 0)
        deadlocks = info.get('current_deadlocks', 0)
        trajectory_reward = sum([np.sum(buffer.rewards[i]) for i in range(num_agents)])
        
        # Write to TensorBoard
        writer.add_scalar("Metrics/Mean_Episode_Reward", trajectory_reward, iteration)
        writer.add_scalar("Metrics/Total_Collisions", collisions, iteration)
        writer.add_scalar("Metrics/Total_Deadlocks", deadlocks, iteration)
        writer.add_scalar("Losses/Actor_Loss", actor_loss, iteration)
        writer.add_scalar("Losses/Critic_Loss", critic_loss, iteration)
        
        print(f"{iteration:5d} | {trajectory_reward:20.2f} | {actor_loss:12.4f} | {critic_loss:12.4f}")
        
        # Save the model whenever we hit a new highest reward, and at the very end
        if trajectory_reward >= best_reward:
            best_reward = trajectory_reward
            torch.save(trainer.network.state_dict(), "outputs/shared_ppo_model.pt")
            
        buffer.clear()
        
    writer.close()
    
    # Save the final model just to be safe
    torch.save(trainer.network.state_dict(), "outputs/shared_ppo_model.pt")
    print("Training complete. Models and TensorBoard logs saved.")

if __name__ == '__main__':
    main()
