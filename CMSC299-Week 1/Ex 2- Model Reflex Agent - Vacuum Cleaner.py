'''
Model-Based Reflex Agent for Vacuum World
'''

# define agent object and functions

class VacuumAgent:
    def __init__(self):
        self.model = {'A': 'Unknown', 'B': 'Unknown', 'location': 'Unknown'}
        self.action_history = []
        
    def update_model(self, location, status):   # Update internal model based on percept
        self.model['location'] = location
        self.model[location] = status

    def decide_action(self, location, status):  # Decide next action based on model
        self.update_model(location, status)
    
        if status == 'Dirty':
            action = 'Suck'
        elif location == 'A':
            action = 'Right'
        else:
            action = 'Left'
    
        self.action_history.append((location, status, action))
        return action

# Agent and sample percept data

agent = VacuumAgent()
percepts = [('A', 'Dirty'), ('B', 'Clean'), ('A', 'Clean')]

# Produce outcome

print("\nModel-Based Reflex Agent - Original Example")
print("=" * 50)

for location, status in percepts:
    action = agent.decide_action(location, status)

    print(f"Location: {location}, Status: {status} -> Action: {action}")
    print(f"Model State: {agent.model}")
