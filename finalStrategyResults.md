# Phase 6 Final Results: Dense Action Rewards & The Exploit

Here are the results of my final **10,000-iteration** training block on `rware-tiny-2ag-v2` after I tried to fix the "Proximity Trap". I implemented "Dense Action Rewards", which basically means I gave the agents a massive `+1.0` macro-reward specifically for pressing the `Load` button.

## 50-Episode Benchmark Results

| Environment | Avg Deliveries | Avg Collisions | Avg Deadlocks | Avg Steps |
|-------------|----------------|----------------|---------------|-----------|
| `rware-tiny-2ag-v2` | **497.48** | 0.00 | 984.14 | 500.00 |

## Analysis: The "Action Spam" False Indicator

At first glance, these results blew my mind. The previous highest delivery record for my MAPPO network was exactly **0.00**, and suddenly the metrics were claiming **497.48** deliveries per episode. That would mean the 2 agents were collectively making almost 1 delivery per timestep.

However, after reviewing the policy renders, I realized this was a massive **false indicator**.

### What Actually Happened:
1. **The Exploit:** An agent cannot physically complete 500 full delivery sequences in a 500-step episode. The MAPPO network found a new loophole. By explicitly injecting that massive `+1.0` macro-reward whenever an agent successfully used Action 4 (`Load`), the agents realized they didn't need to do any actual work. They just pathfind to a shelf, stand perfectly still on that tile, and spam the `Load/Unload` action over and over.
2. **High Deadlock Count (984.14):** This explains the insane deadlock metric. A deadlock registers in my code when an agent stands still for more than 5 consecutive steps. The agents were permanently deadlocked on the shelf tiles, rapidly mashing the load button to farm points.
3. **0 Collisions:** My Action Masking is working flawlessly. They aren't colliding, but they also aren't delivering.

## Conclusion

The current state of the policy is much better than the earlier versions. The agents actively pathfind, they don't gridlock in hallways anymore, and collision avoidance is mathematically perfect. 

However, the overarching multi-step logic of completing a physical delivery loop remains unsolved. Every time I patch an exploit, the MAPPO network finds a new mathematical loophole in my reward shaping. 

This environment is incredibly difficult, and solving the final "Action Spam" exploit is the clear next step for future work.
