# Final 10k Iteration Results: Curriculum Learning & Dense Rewards

This is the log from my full **10,000-iteration** training block using Curriculum Learning and the enhanced Dense Pathfinding Proxy. I raised `dense_reward_step` to `+0.05` to fix the math issue where the rewards were canceling out.

## 50-Episode Benchmark Results

| Environment | Avg Deliveries | Avg Collisions | Avg Deadlocks | Avg Steps |
|-------------|----------------|----------------|---------------|-----------|
| `rware-tiny-2ag-v2` | **0.00** | 0.44 | 0.00 | 500.00 |

## Analysis: Why 0 Deliveries?

Even though I saw the Neural Network receiving positive rewards during training (averaging `+0.01` per step in my logs), the agents still hit **0.00** deliveries during the evaluation. 

This taught me a massive lesson about reward shaping traps:
1. **The Proximity Trap:** My Dense Pathfinding Proxy heavily rewarded the agent for minimizing its Manhattan distance to the target shelf. The neural network successfully learned to sprint directly to the shelf.
2. **Missing the "Load" Action:** In RWARE, just standing on the shelf tile isn't enough. The agent has to explicitly press `Action 4: Load/Unload` while standing there to pick it up. 
3. **The Local Minimum:** Because my proxy only rewarded *proximity*, the best strategy the agent found was to run straight to the shelf and just stand next to it forever to farm the maximum proximity rewards. It never learned to actually press the "Load" button because doing so didn't give it any immediate pathfinding points.

This is why collisions went up slightly (from 0.14 to 0.44): both agents were aggressively pathfinding to the exact same shelf and bunching up next to it like a magnet.

This proved to me that Curriculum Learning and Dense Pathfinding are amazing for teaching navigation, but they absolutely suck at teaching discrete interaction logic (Navigation -> Loading -> Navigation -> Unloading). This is what forced me to eventually implement the hardcoded Subsumption Architecture to override the "Load" button entirely.
