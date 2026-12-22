"""
Simple Reflex Agent for Vacuum Cleaner World

Percept: location and dirt status (Location, Status)
Returns: action (Suck, Left, Right, NoOp)
"""
# function definition

def simple_reflex_agent(percept):
    location, status = percept
    if status == 'Dirty':
        return 'Suck'
    elif location == 'A':
        return 'Right'
    else:
        return 'Left'

# data

percepts = [('A', 'Dirty'), ('B', 'Clean'), ('A', 'Clean'), ('B', 'Dirty')]

# report actions

print("Simple Reflex Agent - Original Example")

print("=" * 50)

for percept in percepts:
    action = simple_reflex_agent(percept)
    print(f"Percept: {percept} -> Action: {action}")