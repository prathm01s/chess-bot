import gymnasium as gym

class WarehouseAnalyticsWrapper(gym.Wrapper):
    """
    Custom Gymnasium Wrapper for the Multi-Robot Warehouse (RWARE) environment.
    Hooks into the step function to calculate and track collisions,
    stagnation (deadlocks), and custom reward modifications.
    """
    def __init__(self, env, reward_shaping=None):
        super().__init__(env)
        # default reward shaping
        self.reward_shaping = reward_shaping or {
            "curriculum_learning": False,
            "dense_pathfinding": False,
            "dense_reward_step": 0.01,
            "dense_penalty_step": -0.01,
            "collision_penalty": -0.1,
            "stagnation_penalty": 0.0,
            "stagnation_threshold": 10,
            "step_penalty": -0.01,
            "delivery_reward_multiplier": 1.0
        }
        # Dictionary to track the last known position of each agent
        self.agent_positions = {}
        # Dictionary to track the number of consecutive timesteps an agent hasn't moved
        self.stagnation_counters = {}
        # Dictionary to track the previous manhattan distance to target
        self.prev_distances = {}
        # Analytics counter for cumulative collisions
        self.total_collisions = 0
        
    def _get_nearest_distance(self, pos, targets):
        if not targets:
            return 0
        return min(abs(pos[0] - t[0]) + abs(pos[1] - t[1]) for t in targets)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Initialize positions and stagnation counters
        unwrapped_env = self.env.unwrapped
        self.agent_positions = {}
        self.stagnation_counters = {}
        self.prev_distances = {}
        self.agent_carrying = {}
        self.total_collisions = 0
        
        for i, agent in enumerate(unwrapped_env.agents):
            curr_pos = (agent.x, agent.y)
            self.agent_positions[i] = curr_pos
            self.stagnation_counters[i] = 0
            
            is_carrying = getattr(agent, 'carrying_shelf', False)
            self.agent_carrying[i] = is_carrying
            
            # calculate initial target distance
            if is_carrying:
                targets = unwrapped_env.goals
            else:
                targets = [(s.x, s.y) for s in getattr(unwrapped_env, 'request_queue', getattr(unwrapped_env, 'shelfs', []))]
            
            self.prev_distances[i] = self._get_nearest_distance(curr_pos, targets)
            
        return obs, info
        
    def step(self, action):
        # Execute the standard environment step
        obs, rewards, terminated, truncated, info = self.env.step(action)
        
        unwrapped_env = self.env.unwrapped
        
        # Convert rewards to a list for individual modification
        individual_rewards = list(rewards)
        current_deadlocks = 0
        
        for i, agent in enumerate(unwrapped_env.agents):
            curr_pos = (agent.x, agent.y)
            prev_pos = self.agent_positions.get(i, curr_pos)
            
            # apply delivery reward multiplier
            if rewards[i] > 0:
                individual_rewards[i] *= self.reward_shaping.get("delivery_reward_multiplier", 1.0)
            
            # 1. Check for collision
            if action[i] == 1 and curr_pos == prev_pos:
                individual_rewards[i] += self.reward_shaping.get("collision_penalty", -0.1)
                self.total_collisions += 1
                
            # 2. Add a small penalty per timestep for efficiency
            individual_rewards[i] += self.reward_shaping.get("step_penalty", -0.01)
            
            # 3. Track stagnation / deadlocks
            is_at_delivery = (curr_pos in unwrapped_env.goals)
            
            if curr_pos == prev_pos:
                self.stagnation_counters[i] += 1
            else:
                self.stagnation_counters[i] = 0
                
            stag_thresh = self.reward_shaping.get("stagnation_threshold", 10)
            if self.stagnation_counters[i] > stag_thresh and not is_at_delivery:
                current_deadlocks += 1
                individual_rewards[i] += self.reward_shaping.get("stagnation_penalty", 0.0)
                
            # 4. Dense Pathfinding Rewards
            if self.reward_shaping.get("dense_pathfinding", False):
                if getattr(agent, 'carrying_shelf', False):
                    targets = unwrapped_env.goals
                else:
                    # Target requested shelves, fallback to any shelf if queue is empty/missing
                    targets = [(s.x, s.y) for s in getattr(unwrapped_env, 'request_queue', getattr(unwrapped_env, 'shelfs', []))]
                
                curr_dist = self._get_nearest_distance(curr_pos, targets)
                prev_dist = self.prev_distances.get(i, curr_dist)
                
                if curr_dist < prev_dist:
                    individual_rewards[i] += self.reward_shaping.get("dense_reward_step", 0.01)
                elif curr_dist > prev_dist:
                    individual_rewards[i] += self.reward_shaping.get("dense_penalty_step", -0.01)
                
                self.prev_distances[i] = curr_dist
                
            # 4.5. Dense Action Reward for Loading
            is_currently_carrying = getattr(agent, 'carrying_shelf', False)
            was_carrying = self.agent_carrying.get(i, False)
            
            # If the agent was not carrying a shelf, and now IS carrying a shelf, it successfully used Action 4 (Load)
            if not was_carrying and is_currently_carrying:
                individual_rewards[i] += self.reward_shaping.get("load_reward_bonus", 1.0)
                
            # If the agent WAS carrying a shelf, and now IS NOT, it dropped it.
            if was_carrying and not is_currently_carrying:
                # If they are NOT on a goal tile, they dropped it illegally/incorrectly.
                if curr_pos not in unwrapped_env.goals:
                    individual_rewards[i] += self.reward_shaping.get("unload_penalty", -1.0)

            # Update position and state for the next step
            self.agent_positions[i] = curr_pos
            self.agent_carrying[i] = is_currently_carrying
            
        # 5. Expose custom metrics in the returned info dictionary
        info['total_collisions'] = self.total_collisions
        info['current_deadlocks'] = current_deadlocks
        info['individual_rewards'] = individual_rewards
        info['true_deliveries'] = sum(1 for r in rewards if r > 0)
        
        return obs, individual_rewards, terminated, truncated, info
