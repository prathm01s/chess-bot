import os
import numpy as np

sessions = [
    "rware-tiny-2ag-v2_20260610_010100",
    "rware-small-4ag-v2_20260610_010100",
    "rware-medium-6ag-v2_20260610_010100",
    "rware-large-10ag-v2_20260610_010100",
    "rware-tiny-2ag-v2_20260610_011752",
    "rware-small-4ag-v2_20260610_011752",
    "rware-medium-6ag-v2_20260610_011752",
    "rware-large-10ag-v2_20260610_011752",
]

for s in sessions:
    out_dir = os.path.join("results", s, "outputs")
    if not os.path.exists(out_dir):
        continue
        
    print(f"--- Session: {s} ---")
    
    r_del = np.mean(np.load(os.path.join(out_dir, "rand_deliveries.npy")))
    m_del = np.mean(np.load(os.path.join(out_dir, "mappo_deliveries.npy")))
    print(f"Deliveries -> Random: {r_del:.2f} | MAPPO: {m_del:.2f}")

    r_col = np.mean(np.load(os.path.join(out_dir, "rand_collisions.npy")))
    m_col = np.mean(np.load(os.path.join(out_dir, "mappo_collisions.npy")))
    print(f"Collisions -> Random: {r_col:.2f} | MAPPO: {m_col:.2f}")
    
    r_dl = np.mean(np.load(os.path.join(out_dir, "rand_deadlocks.npy")))
    m_dl = np.mean(np.load(os.path.join(out_dir, "mappo_deadlocks.npy")))
    print(f"Deadlocks  -> Random: {r_dl:.2f} | MAPPO: {m_dl:.2f}")
    print()
