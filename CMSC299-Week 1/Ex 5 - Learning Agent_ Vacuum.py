'''Agent Type 5: Learning Agent: Vacuum cleaner'''

# Performance Standard / Critic parameters
# Reward for sucking dirt, penalty for moving or staying idle without cleaning
REWARD_SUCK = 10
PENALTY_MOVE = -1
PENALTY_NOOP = -5

# Initial action probabilities or state-action table (Learning Element)
# Maps (location, status) -> preferred action weights
policy_table = {
    ('A', 'Dirty'): 'Suck',
    ('A', 'Clean'): 'Right',
    ('B', 'Dirty'): 'Suck',
    ('B', 'Clean'): 'Left'
}

performance_score = 0

def critic(percept, action):
    """Evaluates the action taken given the percept."""
    location, status = percept
    if action == 'Suck' and status == 'Dirty':
        return REWARD_SUCK
    elif action in ['Left', 'Right']:
        return PENALTY_MOVE
    else:
        return PENALTY_NOOP

def learning_agent(percept):
    """Learning element updates the policy based on experience."""
    global performance_score
    location, status = percept
    
    # 1. Performance element chooses action based on current policy
    action = policy_table.get(percept, 'NoOp')
    
    # 2. Critic evaluates the action
    reward = critic(percept, action)
    performance_score += reward
    
    # 3. Learning element adapts (e.g., if reward is low, modify behavior)
    # For demonstration, if we encounter a clean spot and moved, we learn to NoOp if already optimal
    if status == 'Clean' and action != 'NoOp':
        # Adapt rule to be smarter next time
        policy_table[percept] = 'NoOp'
        
    return action, reward

# Data percepts
percepts = [('A', 'Dirty'), ('B', 'Clean'), ('A', 'Clean'), ('B', 'Dirty')]

print('Learning Reflex Agent - Modified Example')
print('=' * 50)
for percept in percepts:
    action, reward = learning_agent(percept)
    print(f'Percept: {percept} -> Action: {action} | Reward: {reward}')

print(f'Total Performance Score: {performance_score}')
