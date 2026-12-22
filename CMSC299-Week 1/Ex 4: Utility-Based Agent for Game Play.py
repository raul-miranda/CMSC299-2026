'''Ex 4: Utility-Based Agent for Game Play'''

# define object and functions

class UtilityBasedAgent:
    def __init__(self):
        self.utility_scores = {}

    def calculate_utility(self, state):
        """Calculate utility for a given state"""
        # Example: chess board evaluation
        return self.utility_scores.get(state, 0)

    def select_best_action(self, possible_states):
        """Select action that maximizes utility"""
        best_state = max(possible_states, 
                        key=lambda s: self.calculate_utility(s))
        return best_state

# agent and data

agent = UtilityBasedAgent()
agent.utility_scores = {'State_A': 5, 'State_B': 10, 'State_C': 8}
possible_states = ['State_A', 'State_B', 'State_C']

# output

print("\nUtility-Based Agent - Original Example")
print("=" * 50)
best = agent.select_best_action(possible_states)
print(f"Best State: {best} with Utility: {agent.utility_scores[best]}")