# Evaluation Results: The Lazy Agent Problem

I ran some 50-episode benchmarks comparing my trained MAPPO policy against a standard random baseline. 

The goal was simple: maximize shelf deliveries while minimizing collisions and deadlocks. However, the data revealed a pretty classic MARL failure mode that I had to deal with.

## The Benchmark Data

**rware-tiny-2ag-v2**
- **Deliveries (per ep):** Baseline ~0.04 | MAPPO: 0.00
- **Collisions (per ep):** Baseline ~62 | MAPPO: 0.00
- **Deadlocks (per ep):** Baseline ~217 | MAPPO: ~950

**rware-small-4ag-v2**
- **Deliveries (per ep):** Baseline ~0.08 | MAPPO: 0.00
- **Collisions (per ep):** Baseline ~143 | MAPPO: 0.00
- **Deadlocks (per ep):** Baseline ~503 | MAPPO: ~1930

**rware-medium-6ag-v2**
- **Deliveries (per ep):** Baseline ~0.07 | MAPPO: 0.00
- **Collisions (per ep):** Baseline ~225 | MAPPO: 0.02
- **Deadlocks (per ep):** Baseline ~790 | MAPPO: ~2813

**rware-large-10ag-v2**
- **Deliveries (per ep):** Baseline ~0.08 | MAPPO: 0.00
- **Collisions (per ep):** Baseline ~387 | MAPPO: 0.00
- **Deadlocks (per ep):** Baseline ~1347 | MAPPO: ~4860

## What Went Wrong

Looking at this data, it's clear the agents fell into a "Lazy Agent" or "Safety-First" local optima.

1. **They learned to avoid collisions perfectly:** While the random baseline was crashing hundreds of times, my MAPPO agents achieved a flawless 0.00 collision rate across the board.
2. **They stopped trying to deliver:** Because they were so afraid of getting a collision penalty, they figured out the safest possible action was to just stand completely still. So they achieved exactly 0 deliveries.
3. **Deadlocks skyrocketed:** Because everyone was just standing still in their spawn locations refusing to move, the environment's deadlock metric triggered constantly. The deadlocks were almost 4x higher than the random baseline.

It turns out my reward shaping was way too heavily skewed toward collision avoidance. To fix this, I need to either drop the collision penalty significantly, crank up the delivery reward, or add some kind of exploration bonus to force them to move.
