import os
import torch
import imageio
import numpy as np
import gymnasium as gym

from warehouse_wrapper import WarehouseAnalyticsWrapper
from mappo_models import MAPPO_Actor
from mappo_train import get_action_masks, get_augmented_obs
from baselines import RandomBaseline

def evaluate_random_baseline(env):
    """
    Evaluates the Random Baseline for a single full 500-step episode
    to benchmark against the trained model.
    """
    obs, info = env.reset()
    policy = RandomBaseline(env.action_space)
    steps = 0
    done = False
    deliveries = 0
    
    while not done and steps < 500:
        actions = policy.act(obs, env)
        obs, rewards, term, trunc, info = env.step(actions)
        done = term or trunc
        steps += 1
        deliveries += sum(1 for r in rewards if r > 0.5)
        
    return steps, deliveries

def main():
    print("Initializing Visual Execution Script...")
    os.makedirs("outputs", exist_ok=True)
    
    env_id = "rware-tiny-2ag-v2"
    # Enable rendering mode for visual capture
    base_env = gym.make(env_id, render_mode="rgb_array")
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = MAPPO_Actor(obs_dim + num_agents, action_dim).to(device)
    
    model_path = "outputs/mappo_actor_model.pt"
    if not os.path.exists(model_path):
        model_path = "outputs/shared_ppo_model.pt"
        
    try:
        actor.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Success: Loaded trained policy from {model_path}.")
    except FileNotFoundError:
        print(f"Warning: {model_path} not found. Capturing visual output with an untrained policy.")
        
    actor.eval()
    
    obs, info = env.reset()
    done = False
    frames = []
    
    steps = 0
    deliveries = 0
    deadlocks = 0
    
    print("Recording Trained MAPPO Policy...")
    while not done and steps < 500:
        # Capture raw RGB frames directly from environment
        frame = env.unwrapped.render(mode="rgb_array")
        if frame is not None:
            frames.append(frame)
            
        masks = get_action_masks(env)
        aug_obs_list = get_augmented_obs(obs, num_agents)
        aug_obs_tensor = torch.tensor(aug_obs_list, dtype=torch.float32).to(device)
        masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(device)
        
        with torch.no_grad():
            features = actor.net(aug_obs_tensor)
            logits = actor.action_head(features)
            
            # Re-apply explicit action masks to ensure physical topological boundaries are respected
            masked_logits = logits.masked_fill(masks_tensor == 0, -1e10)
            
            # Deterministic Policy: Pure exploitation via argmax
            actions_tensor = torch.argmax(masked_logits, dim=-1)
            
        actions = actions_tensor.cpu().numpy().tolist()
        
        obs, rewards, term, trunc, info = env.step(actions)
        done = term or trunc
        steps += 1
        
        deliveries += sum(1 for r in rewards if r > 0.5)
        deadlocks += info.get('current_deadlocks', 0)
        
    collisions = info.get('total_collisions', 0)
    
    gif_path = "outputs/trained_cooperative_agents.gif"
    if frames:
        print(f"Compiling {len(frames)} frames into optimized GIF...")
        imageio.mimsave(gif_path, frames, fps=10)
        print(f"Visual render safely saved to {gif_path}")
        
    print("Processing comparative Random Baseline metric...")
    random_steps, random_deliveries = evaluate_random_baseline(env)
    
    # Calculate performance gains
    steps_saved = max(0, random_steps - steps)
    
    print("\n" + "="*60)
    print("EPISODE VISUALIZATION SUMMARY")
    print("="*60)
    print(f"Total Steps Taken:              {steps}")
    print(f"Total Shelves Delivered:        {deliveries}")
    print(f"Total Network Collisions:       {collisions}")
    print(f"Total Gridlock Deadlocks:       {deadlocks}")
    print("-" * 60)
    print(f"Random Baseline Equivalent:     {random_steps} Steps (Deliveries: {random_deliveries})")
    print(f"Total Timesteps Optimized:      {steps_saved} Steps Saved")
    print("="*60)

if __name__ == "__main__":
    main()
