import numpy as np
import os

folder = "results/rware-tiny-2ag-v2_20260611_215014/outputs"
collisions = np.load(os.path.join(folder, "mappo_collisions.npy"))
deliveries = np.load(os.path.join(folder, "mappo_deliveries.npy"))
deadlocks = np.load(os.path.join(folder, "mappo_deadlocks.npy"))
steps = np.load(os.path.join(folder, "mappo_steps.npy"))

print(f"Average Deliveries: {np.mean(deliveries):.2f}")
print(f"Average Collisions: {np.mean(collisions):.2f}")
print(f"Average Deadlocks:  {np.mean(deadlocks):.2f}")
print(f"Average Steps:      {np.mean(steps):.2f}")
