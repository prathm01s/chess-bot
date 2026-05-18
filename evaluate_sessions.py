import os
import torch
import numpy as np
import imageio
import matplotlib.pyplot as plt
import gymnasium as gym
import argparse
import json

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from baselines import RandomBaseline
from mappo_models import MAPPO_Actor
from trainer import get_action_masks, get_augmented_obs

def generate_gif(env, policy, num_agents, device, output_dir):
    obs, info = env.reset()
    frames = []
    done = False
    steps = 0
    
    print("Recording Trained MAPPO Policy GIF...")
    while not done and steps < 500:
        frame = env.unwrapped.render(mode="rgb_array")
        if frame is not None:
            frames.append(frame)
            
        masks = get_action_masks(env)
        aug_obs_tensor = torch.tensor(get_augmented_obs(obs, num_agents), dtype=torch.float32).to(device)
        masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(device)
        
        with torch.no_grad():
            features = policy.net(aug_obs_tensor)
            logits = policy.action_head(features)
            masked_logits = logits.masked_fill(masks_tensor == 0, -1e10)
            actions_tensor = torch.argmax(masked_logits, dim=-1)
            
        actions = actions_tensor.cpu().numpy().tolist()
        obs, rewards, term, trunc, info = env.step(actions)
        done = term or trunc
        steps += 1
        
    if frames:
        gif_path = os.path.join(output_dir, "trained_policy.gif")
        imageio.mimsave(gif_path, frames, fps=10)
        print(f"Visual render safely saved to {gif_path}")
    else:
        print("Warning: No frames were captured.")

def run_evaluation(env, policy, num_agents, num_episodes, is_neural, device=None):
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
                actions = policy.act(obs, env)
                
            obs, rewards, term, trunc, info = env.step(actions)
            done = term or trunc
            ep_steps += 1
            
            ep_del += info.get('true_deliveries', 0)
            ep_dl += info.get('current_deadlocks', 0)
            
        deliveries_arr.append(ep_del)
        collisions_arr.append(info.get('total_collisions', 0))
        deadlocks_arr.append(ep_dl)
        steps_arr.append(ep_steps)
        
    return deliveries_arr, collisions_arr, deadlocks_arr, steps_arr

def plot_results(rand_res, mappo_res, output_dir):
    labels = ['Random Baseline', 'Masked MAPPO']
    
    def bar_plot(metric_idx, title, ylabel, filename):
        means = [np.mean(rand_res[metric_idx]), np.mean(mappo_res[metric_idx])]
        stds = [np.std(rand_res[metric_idx]), np.std(mappo_res[metric_idx])]
        
        plt.figure(figsize=(7, 5))
        bars = plt.bar(labels, means, yerr=stds, capsize=10, color=['#ff9999','#99ff99'], edgecolor='black', linewidth=1.5)
        plt.title(title, fontsize=14, fontweight='bold', pad=15)
        plt.ylabel(ylabel, fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.05*max(means+stds+ [1]), f'{yval:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
            
        plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', dpi=300)
        plt.close()

    def box_plot(metric_idx, title, ylabel, filename):
        data = [rand_res[metric_idx], mappo_res[metric_idx]]
        plt.figure(figsize=(7, 5))
        bplot = plt.boxplot(data, patch_artist=True, labels=labels,
                            boxprops=dict(facecolor='#ffcc99', color='black', linewidth=1.5),
                            medianprops=dict(color='red', linewidth=2),
                            whiskerprops=dict(linewidth=1.5),
                            capprops=dict(linewidth=1.5))
                            
        colors = ['#ff9999', '#99ff99']
        for patch, color in zip(bplot['boxes'], colors):
            patch.set_facecolor(color)
            
        plt.title(title, fontsize=14, fontweight='bold', pad=15)
        plt.ylabel(ylabel, fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', dpi=300)
        plt.close()

    def save_raw_arrays(rand_res, mappo_res, output_dir):
        raw_out_dir = os.path.join(output_dir, "outputs")
        os.makedirs(raw_out_dir, exist_ok=True)
        np.save(os.path.join(raw_out_dir, "rand_deliveries.npy"), rand_res[0])
        np.save(os.path.join(raw_out_dir, "rand_collisions.npy"), rand_res[1])
        np.save(os.path.join(raw_out_dir, "rand_deadlocks.npy"), rand_res[2])
        np.save(os.path.join(raw_out_dir, "rand_steps.npy"), rand_res[3])
        
        np.save(os.path.join(raw_out_dir, "mappo_deliveries.npy"), mappo_res[0])
        np.save(os.path.join(raw_out_dir, "mappo_collisions.npy"), mappo_res[1])
        np.save(os.path.join(raw_out_dir, "mappo_deadlocks.npy"), mappo_res[2])
        np.save(os.path.join(raw_out_dir, "mappo_steps.npy"), mappo_res[3])
        print(f"Raw data arrays saved to {raw_out_dir}/")

    bar_plot(0, 'Average Shelves Delivered per Episode', 'Deliveries', 'benchmark_deliveries.png')
    bar_plot(1, 'Average Structural Collisions per Episode', 'Collisions', 'benchmark_collisions.png')
    box_plot(2, 'Distribution of Deadlock Stagnations', 'Deadlock Occurrences', 'benchmark_deadlocks.png')
    box_plot(3, 'Distribution of Episode Lengths', 'Steps', 'benchmark_steps.png')
    
    save_raw_arrays(rand_res, mappo_res, output_dir)
    print(f"Visualizations saved to {output_dir}/")

def main():
    parser = argparse.ArgumentParser(description="Evaluate a specific trained MAPPO session.")
    parser.add_argument("--session_dir", type=str, required=True, help="Path to the saved session directory (e.g., saved_sessions/rware-tiny-2ag-v2_20260610_153000)")
    args = parser.parse_args()
    
    session_dir = args.session_dir
    
    if not os.path.exists(session_dir):
        print(f"Error: Session directory '{session_dir}' does not exist.")
        return
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Beginning Evaluation Pipeline on device: {device}\n")
    
    # Extract env_id from folder name (e.g. rware-tiny-2ag-v2_20260610_153000 -> rware-tiny-2ag-v2)
    folder_name = os.path.basename(os.path.normpath(session_dir))
    env_id = folder_name.rsplit('_', 2)[0]
    
    print(f"{'='*60}")
    print(f"EVALUATING SESSION: {folder_name}")
    print(f"DETECTED ENVIRONMENT: {env_id}")
    print(f"{'='*60}")
    
    model_path = os.path.join(session_dir, "mappo_actor_model.pt")
    if not os.path.exists(model_path):
        print(f"Error: No MAPPO Actor model found in {session_dir}.")
        return
        
    # Output to timestamped results folder to prevent overwriting
    output_dir = os.path.join("results", folder_name)
    os.makedirs(output_dir, exist_ok=True)
    
    config_path = os.path.join(session_dir, "training_config.json")
    reward_shaping = None
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            saved_config = json.load(f)
            reward_shaping = saved_config.get("reward_shaping", None)
    
    base_env = gym.make(env_id, render_mode="rgb_array")
    env = WarehouseAnalyticsWrapper(base_env, reward_shaping=reward_shaping)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    policy = MAPPO_Actor(obs_dim + num_agents, action_dim).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()
    
    # 1. Generate GIF
    generate_gif(env, policy, num_agents, device, output_dir)
    
    # 2. Benchmarking
    print(f"Running Rigorous Benchmark (50 Episodes) for {env_id}...")
    
    # We drop the environment render mode for benchmarking speed
    env.close()
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env, reward_shaping=reward_shaping)
    
    random_policy = RandomBaseline(env.action_space)
    rand_res = run_evaluation(env, random_policy, num_agents, 50, is_neural=False)
    mappo_res = run_evaluation(env, policy, num_agents, 50, is_neural=True, device=device)
    
    plot_results(rand_res, mappo_res, output_dir)
    print(f"Evaluation for {folder_name} complete.\n")

if __name__ == "__main__":
    main()
