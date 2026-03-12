import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

import rware
from rware.warehouse import Direction
from warehouse_wrapper import WarehouseAnalyticsWrapper
from mappo_models import MAPPO_Actor, MAPPO_Critic

def get_action_masks(env):
    """
    Computes an explicit Action Mask for each agent at the current timestep.
    Mask rules:
        Valid (1) normally.
        Invalid (0) if the action is FORWARD (1) and executing it results in:
            a) Immediate boundary/wall collision.
            b) Immediate collision with another static agent's current position.
    """
    unwrapped = env.unwrapped
    grid_size = unwrapped.grid_size
    
    # Store static agent positions
    agent_positions = set((a.x, a.y) for a in unwrapped.agents)
    masks = []
    
    for agent in unwrapped.agents:
        # Default all 5 RWARE discrete actions to Valid (1.0)
        mask = np.ones(5, dtype=np.float32)
        
        # Extrapolate target location for a potential FORWARD move
        tx, ty = agent.x, agent.y
        if agent.dir == Direction.UP:
            ty -= 1
        elif agent.dir == Direction.DOWN:
            ty += 1
        elif agent.dir == Direction.LEFT:
            tx -= 1
        elif agent.dir == Direction.RIGHT:
            tx += 1
            
        # Check boundary violation (grid_size[0] is height/y-axis, grid_size[1] is width/x-axis)
        out_of_bounds = (tx < 0 or tx >= grid_size[1] or ty < 0 or ty >= grid_size[0])
        
        # Check static agent collision
        hit_agent = (tx, ty) in agent_positions
        
        if out_of_bounds or hit_agent:
            # Mask out the FORWARD action (index 1 in RWARE Action space)
            mask[1] = 0.0
            
        masks.append(mask)
        
    return masks

def get_augmented_obs(obs_list, num_agents):
    augmented = []
    for i in range(num_agents):
        one_hot = np.zeros(num_agents, dtype=np.float32)
        one_hot[i] = 1.0
        aug_obs = np.concatenate([obs_list[i], one_hot])
        augmented.append(aug_obs)
    return np.array(augmented, dtype=np.float32)

class MAPPORolloutBuffer:
    """
    Centralized Rollout Buffer designed for CTDE architectures.
    Stores individual observations and masks for the Actors, 
    and a global joint state + team rewards for the Centralized Critic.
    """
    def __init__(self, num_agents: int, num_steps: int, obs_dim: int, joint_obs_dim: int, action_dim: int):
        self.num_agents = num_agents
        self.num_steps = num_steps
        
        # Individual storage for Actors
        self.observations = [np.zeros((num_steps, obs_dim), dtype=np.float32) for _ in range(num_agents)]
        self.action_masks = [np.zeros((num_steps, action_dim), dtype=np.float32) for _ in range(num_agents)]
        self.actions = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.log_probs = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        
        # Centralized storage for Critic and logging
        self.joint_observations = np.zeros((num_steps, joint_obs_dim), dtype=np.float32)
        self.team_rewards = np.zeros((num_steps,), dtype=np.float32)
        self.team_values = np.zeros((num_steps,), dtype=np.float32)
        self.terminals = np.zeros((num_steps,), dtype=np.float32)
        
        self.indiv_rewards_log = [np.zeros((num_steps,), dtype=np.float32) for _ in range(num_agents)]
        self.step = 0
        
    def store(self, obs: list, masks: list, joint_obs: np.ndarray, actions: list, log_probs: list, 
              rewards: list, team_value: float, done: bool):
        for i in range(self.num_agents):
            self.observations[i][self.step] = obs[i]
            self.action_masks[i][self.step] = masks[i]
            self.actions[i][self.step] = actions[i]
            self.log_probs[i][self.step] = log_probs[i]
            self.indiv_rewards_log[i][self.step] = rewards[i]
            
        self.joint_observations[self.step] = joint_obs
        
        # Combine all individual rewards to generate the global team reward
        self.team_rewards[self.step] = sum(rewards)
        self.team_values[self.step] = team_value
        self.terminals[self.step] = float(done)
        
        self.step += 1
        
    def clear(self):
        self.step = 0

class MAPPOTrainer:
    def __init__(self, num_agents: int, obs_dim: int, joint_obs_dim: int, action_dim: int, 
                 lr: float = 3e-4, gamma: float = 0.99, gae_lambda: float = 0.95, 
                 clip_coef: float = 0.2, ent_coef: float = 0.01):
        self.num_agents = num_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # CTDE Setup: Decentralized Actor vs Centralized Critic
        self.actor = MAPPO_Actor(obs_dim + num_agents, action_dim).to(self.device)
        self.critic = MAPPO_Critic(joint_obs_dim).to(self.device)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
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
        
    def update(self, buffer: MAPPORolloutBuffer, next_joint_obs: np.ndarray, next_done: bool, num_epochs: int = 4):
        # 1. Calculate next value purely from the centralized Critic
        with torch.no_grad():
            next_joint_obs_tensor = torch.tensor(next_joint_obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            next_val = self.critic(next_joint_obs_tensor).squeeze(0).cpu().numpy()[0]
            
        # 2. Compute GAE using Centralized Team Values
        advantages, returns = self.compute_gae(buffer.team_rewards, buffer.team_values, buffer.terminals, next_val, next_done)
        
        b_advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        b_returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        b_joint_obs = torch.tensor(buffer.joint_observations, dtype=torch.float32).to(self.device)
        
        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        # 3. Compile local Actor data batches across all agents
        b_obs_list = []
        b_masks_list = []
        b_actions_list = []
        b_log_probs_list = []
        
        for i in range(self.num_agents):
            # Apply identical one-hot encoding logic as execution time
            one_hot = np.zeros((len(buffer.observations[i]), self.num_agents), dtype=np.float32)
            one_hot[:, i] = 1.0
            aug_b_obs = np.concatenate([buffer.observations[i], one_hot], axis=-1)
            
            b_obs_list.append(aug_b_obs)
            b_masks_list.append(buffer.action_masks[i])
            b_actions_list.append(buffer.actions[i])
            b_log_probs_list.append(buffer.log_probs[i])
            
        b_obs_all = torch.tensor(np.concatenate(b_obs_list, axis=0), dtype=torch.float32).to(self.device)
        b_masks_all = torch.tensor(np.concatenate(b_masks_list, axis=0), dtype=torch.float32).to(self.device)
        b_actions_all = torch.tensor(np.concatenate(b_actions_list, axis=0), dtype=torch.float32).to(self.device)
        b_log_probs_all = torch.tensor(np.concatenate(b_log_probs_list, axis=0), dtype=torch.float32).to(self.device)
        
        # Duplicate advantages for each agent.
        # PyTorch `.repeat(num_agents)` directly maps `[a0..aT]` -> `[a0..aT, a0..aT]` seamlessly aligning
        # with our array concatenation ordering (Agent 0 first entirely, then Agent 1 entirely).
        b_advantages_all = b_advantages.repeat(self.num_agents)
        
        pg_losses = []
        v_losses = []
        
        for epoch in range(num_epochs):
            # Update Shared Actor using Local Observations and explicit specific Action Masks
            _, new_log_probs, entropy = self.actor(b_obs_all, b_masks_all, b_actions_all)
            
            ratio = torch.exp(new_log_probs - b_log_probs_all)
            pg_loss1 = b_advantages_all * ratio
            pg_loss2 = b_advantages_all * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
            pg_loss = -torch.min(pg_loss1, pg_loss2).mean() - self.ent_coef * entropy.mean()
            
            self.actor_optimizer.zero_grad()
            pg_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()
            
            # Update Centralized Critic
            new_values = self.critic(b_joint_obs).squeeze(-1)
            v_loss = 0.5 * nn.MSELoss()(new_values, b_returns)
            
            self.critic_optimizer.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()
            
            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            
        return np.mean(pg_losses), np.mean(v_losses)

def main():
    log_dir = "runs/mappo_ctde_experiment"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    # Building Joint Observation Space size
    joint_obs_dim = obs_dim * num_agents
    
    num_steps = 128
    num_iterations = 100
    
    buffer = MAPPORolloutBuffer(num_agents, num_steps, obs_dim, joint_obs_dim, action_dim)
    trainer = MAPPOTrainer(num_agents, obs_dim, joint_obs_dim, action_dim)
    
    os.makedirs("outputs", exist_ok=True)
    best_reward = -float('inf')
    
    obs, info = env.reset()
    done = False
    
    print(f"{'Iter':>5} | {'Mean Rollout Reward':>20} | {'Actor Loss':>12} | {'Critic Loss':>12} | {'Collisions':>12} | {'Deadlocks':>10}")
    print("-" * 85)
    
    for iteration in range(1, num_iterations + 1):
        for step in range(num_steps):
            # Compute action masks ensuring collision avoidance
            masks = get_action_masks(env)
            
            # Form Global Joint State by globally concatenating
            joint_obs = np.concatenate(obs, axis=0)
            
            aug_obs_list = get_augmented_obs(obs, num_agents)
            aug_obs_tensor = torch.tensor(aug_obs_list, dtype=torch.float32).to(trainer.device)
            masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(trainer.device)
            joint_obs_tensor = torch.tensor(joint_obs, dtype=torch.float32).unsqueeze(0).to(trainer.device)
            
            with torch.no_grad():
                # Value calculation from Centralized Critic
                team_value = trainer.critic(joint_obs_tensor).squeeze(0).cpu().numpy()[0]
                
                # Action sampling from masked Decentralized Actor
                actions_tensor, log_probs_tensor, _ = trainer.actor(aug_obs_tensor, masks_tensor)
                
            actions = actions_tensor.cpu().numpy().tolist()
            log_probs = log_probs_tensor.cpu().numpy().tolist()
            
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            
            buffer.store(obs, masks, joint_obs, actions, log_probs, rewards, team_value, done)
            obs = next_obs
            
            if done:
                obs, info = env.reset()
                done = False
                
        # Prep next values for GAE
        next_joint_obs = np.concatenate(obs, axis=0)
        
        actor_loss, critic_loss = trainer.update(buffer, next_joint_obs, float(done))
        
        collisions = info.get('total_collisions', 0)
        deadlocks = info.get('current_deadlocks', 0)
        
        # Display cumulative team trajectory reward
        trajectory_reward = sum([np.sum(buffer.indiv_rewards_log[i]) for i in range(num_agents)])
        
        # Log to TensorBoard
        writer.add_scalar("Metrics/Team_Episode_Reward", trajectory_reward, iteration)
        writer.add_scalar("Metrics/Total_Collisions", collisions, iteration)
        writer.add_scalar("Metrics/Total_Deadlocks", deadlocks, iteration)
        writer.add_scalar("Losses/Actor_Loss", actor_loss, iteration)
        writer.add_scalar("Losses/Critic_Loss", critic_loss, iteration)
        
        print(f"{iteration:5d} | {trajectory_reward:20.2f} | {actor_loss:12.4f} | {critic_loss:12.4f} | {collisions:12d} | {deadlocks:10d}")
        
        if trajectory_reward >= best_reward:
            best_reward = trajectory_reward
            torch.save(trainer.actor.state_dict(), "outputs/mappo_actor_model.pt")
            torch.save(trainer.critic.state_dict(), "outputs/mappo_critic_model.pt")
            
        buffer.clear()
        
    writer.close()
    
    # Final models
    torch.save(trainer.actor.state_dict(), "outputs/mappo_actor_model.pt")
    torch.save(trainer.critic.state_dict(), "outputs/mappo_critic_model.pt")
    print("Training complete. Models and TensorBoard logs saved.")

if __name__ == '__main__':
    main()
