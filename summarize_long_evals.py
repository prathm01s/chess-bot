import numpy as np
import json
import glob
import os

print("Performance Summary: 10,000 Iteration Horizon")
for folder in sorted(glob.glob("results/*_110445/outputs")):
    env_name = folder.split("/")[1].replace("_20260610_110445", "")
    
    collisions = np.load(os.path.join(folder, "mappo_collisions.npy"))
    deliveries = np.load(os.path.join(folder, "mappo_deliveries.npy"))
    deadlocks = np.load(os.path.join(folder, "mappo_deadlocks.npy"))
    steps = np.load(os.path.join(folder, "mappo_steps.npy"))
    
    print(f"\nEnvironment: {env_name}")
    print(f"  Average Deliveries: {np.mean(deliveries):.2f}")
    print(f"  Average Collisions: {np.mean(collisions):.2f}")
    print(f"  Average Deadlocks:  {np.mean(deadlocks):.2f}")
    print(f"  Average Steps:      {np.mean(steps):.2f}")
