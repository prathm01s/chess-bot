import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from baselines import RandomBaseline
from mappo_models import MAPPO_Actor
from models import ActorCriticNetwork
from mappo_train import get_action_masks, get_augmented_obs

def run_evaluation(env, policy, num_agents, num_episodes, is_neural, is_mappo=False, device=None):
    deliveries_arr = []
    collisions_arr = []
    deadlocks_arr = []
    steps_arr = []
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        ep_steps = 0
        ep_dl = 0
        ep_del = 0
        
        while not done and ep_steps < 500:
            if is_neural:
                if is_mappo:
                    masks = get_action_masks(env)
                    aug_obs_tensor = torch.tensor(get_augmented_obs(obs, num_agents), dtype=torch.float32).to(device)
                    masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(device)
                    
                    with torch.no_grad():
                        features = policy.net(aug_obs_tensor)
                        logits = policy.action_head(features)
                        masked_logits = logits.masked_fill(masks_tensor == 0, -1e10)
                        actions_tensor = torch.argmax(masked_logits, dim=-1)
                    actions = actions_tensor.cpu().numpy().tolist()
                else:
                    from train_shared import get_augmented_obs as get_aug_obs_shared
                    aug_obs_tensor = get_aug_obs_shared(obs, num_agents).to(device)
                    with torch.no_grad():
                        features = policy.shared_net(aug_obs_tensor)
                        logits = policy.actor_head(features)
                        actions_tensor = torch.argmax(logits, dim=-1)
                    actions = actions_tensor.cpu().numpy().tolist()
            else:
                actions = policy.act(obs, env)
                
            obs, rewards, term, trunc, info = env.step(actions)
            done = term or trunc
            ep_steps += 1
            
            # Any penalized reward > 0.5 implies a true +1.0 delivery reward
            ep_del += sum(1 for r in rewards if r > 0.5)
            ep_dl += info.get('current_deadlocks', 0)
            
        deliveries_arr.append(ep_del)
        collisions_arr.append(info.get('total_collisions', 0))
        deadlocks_arr.append(ep_dl)
        steps_arr.append(ep_steps)
        
    return deliveries_arr, collisions_arr, deadlocks_arr, steps_arr

def plot_results(rand_res, shared_res, mappo_res):
    os.makedirs("outputs", exist_ok=True)
    labels = ['Random Baseline', 'Shared PPO', 'Masked MAPPO']
    
    def bar_plot(metric_idx, title, ylabel, filename):
        means = [np.mean(rand_res[metric_idx]), np.mean(shared_res[metric_idx]), np.mean(mappo_res[metric_idx])]
        stds = [np.std(rand_res[metric_idx]), np.std(shared_res[metric_idx]), np.std(mappo_res[metric_idx])]
        
        plt.figure(figsize=(9, 6))
        bars = plt.bar(labels, means, yerr=stds, capsize=10, color=['#ff9999','#66b3ff','#99ff99'], edgecolor='black', linewidth=1.5)
        plt.title(title, fontsize=16, fontweight='bold', pad=15)
        plt.ylabel(ylabel, fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add exact values on top of bars
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.05*max(means), f'{yval:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
            
        plt.savefig(f"outputs/{filename}", bbox_inches='tight', dpi=300)
        plt.close()
        
    def box_plot(metric_idx, title, ylabel, filename):
        data = [rand_res[metric_idx], shared_res[metric_idx], mappo_res[metric_idx]]
        plt.figure(figsize=(9, 6))
        bplot = plt.boxplot(data, patch_artist=True, labels=labels,
                            boxprops=dict(facecolor='#ffcc99', color='black', linewidth=1.5),
                            medianprops=dict(color='red', linewidth=2),
                            whiskerprops=dict(linewidth=1.5),
                            capprops=dict(linewidth=1.5))
                            
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        for patch, color in zip(bplot['boxes'], colors):
            patch.set_facecolor(color)
            
        plt.title(title, fontsize=16, fontweight='bold', pad=15)
        plt.ylabel(ylabel, fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(f"outputs/{filename}", bbox_inches='tight', dpi=300)
        plt.close()

    bar_plot(0, 'Average Shelves Delivered per Episode', 'Deliveries', 'benchmark_deliveries.png')
    bar_plot(1, 'Average Structural Collisions per Episode', 'Collisions', 'benchmark_collisions.png')
    box_plot(2, 'Distribution of Deadlock Stagnations', 'Deadlock Occurrences', 'benchmark_deadlocks.png')
    box_plot(3, 'Distribution of Episode Lengths', 'Steps', 'benchmark_steps.png')
    
    print("All benchmark visualizations successfully saved to outputs/ directory.")

def main():
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    num_episodes = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Running Rigorous Benchmark ({num_episodes} Episodes per Policy)...")
    
    print("[1/3] Benchmarking Random Baseline...")
    random_policy = RandomBaseline(env.action_space)
    rand_res = run_evaluation(env, random_policy, num_agents, num_episodes, is_neural=False)
    
    print("[2/3] Benchmarking Shared PPO...")
    shared_model = ActorCriticNetwork(obs_dim + num_agents, action_dim).to(device)
    if os.path.exists("outputs/shared_ppo_model.pt"):
        shared_model.load_state_dict(torch.load("outputs/shared_ppo_model.pt", map_location=device))
    shared_model.eval()
    shared_res = run_evaluation(env, shared_model, num_agents, num_episodes, is_neural=True, is_mappo=False, device=device)
    
    print("[3/3] Benchmarking Masked MAPPO...")
    mappo_actor = MAPPO_Actor(obs_dim + num_agents, action_dim).to(device)
    if os.path.exists("outputs/mappo_actor_model.pt"):
        mappo_actor.load_state_dict(torch.load("outputs/mappo_actor_model.pt", map_location=device))
    mappo_actor.eval()
    mappo_res = run_evaluation(env, mappo_actor, num_agents, num_episodes, is_neural=True, is_mappo=True, device=device)
    
    print("Benchmarking loops complete! Generating intuitive graphs...")
    plot_results(rand_res, shared_res, mappo_res)

if __name__ == "__main__":
    main()
