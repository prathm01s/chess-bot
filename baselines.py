import numpy as np
import random
from enum import Enum

# RWARE Action mapping
class Action(Enum):
    NOOP = 0
    FORWARD = 1
    LEFT = 2
    RIGHT = 3
    TOGGLE_LOAD = 4

# RWARE Direction mapping
class Direction(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

class RandomBaseline:
    """
    Random Baseline: Samples valid random actions uniformly from the environment's
    action space at every step.
    """
    def __init__(self, action_space):
        self.action_space = action_space
        
    def act(self, obs=None, env=None):
        # Gymnasium Tuple spaces return a tuple of actions for each agent
        return self.action_space.sample()

class HeuristicBaseline:
    """
    Greedy/Heuristic Baseline: A simple rule-based agent that accesses the local 
    environment state to move directly toward the nearest unpicked shelf or 
    delivery zone if holding a shelf. Falls back to random moves if no target.
    """
    def __init__(self, action_space):
        self.action_space = action_space
        
    def _get_desired_direction(self, dx, dy):
        if abs(dx) > abs(dy):
            return Direction.RIGHT if dx > 0 else Direction.LEFT
        else:
            return Direction.DOWN if dy > 0 else Direction.UP
            
    def act(self, obs, env):
        unwrapped = env.unwrapped
        actions = []
        
        for i, agent in enumerate(unwrapped.agents):
            x, y = agent.x, agent.y
            carrying = agent.carrying_shelf is not None
            
            target_x, target_y = None, None
            
            if carrying:
                # Find nearest delivery zone (goal)
                goals = unwrapped.goals
                if goals:
                    dists = [abs(g[0] - x) + abs(g[1] - y) for g in goals]
                    best_idx = np.argmin(dists)
                    target_x, target_y = goals[best_idx]
            else:
                # Find nearest requested shelf
                reqs = unwrapped.request_queue
                if reqs:
                    dists = [abs(s.x - x) + abs(s.y - y) for s in reqs]
                    best_idx = np.argmin(dists)
                    target_x, target_y = reqs[best_idx].x, reqs[best_idx].y
                    
            if target_x is not None and target_y is not None:
                dx = target_x - x
                dy = target_y - y
                
                # If we are exactly at the target, attempt to load/unload
                if dx == 0 and dy == 0:
                    actions.append(Action.TOGGLE_LOAD.value)
                else:
                    desired = self._get_desired_direction(dx, dy)
                    if agent.dir == desired:
                        actions.append(Action.FORWARD.value)
                    else:
                        # Simple turning heuristic: always turn left until facing the correct direction
                        actions.append(Action.LEFT.value)
            else:
                # Secondary control: random fallback
                num_actions = self.action_space[0].n if hasattr(self.action_space[0], 'n') else 5
                actions.append(random.randint(0, num_actions - 1))
                
        return tuple(actions)
