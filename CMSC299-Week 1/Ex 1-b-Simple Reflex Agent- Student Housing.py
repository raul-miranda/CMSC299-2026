"""
A simple reflex agent for managing student house cleanliness.

Percept: (room, cleanliness_level)
Cleanliness levels: 'Very Clean', 'Clean', 'Dusty', 'Messy', 'Filthy'
Returns: action (Vacuum, Dust, Organize, DeepClean, NoOp)
"""

# function definition

def house_cleaning_agent(percept):
   
    if cleanliness == 'Filthy':
        return f'{room}: Deep Clean Required'
    elif cleanliness == 'Messy':
        return f'{room}: Organize and Vacuum'
    elif cleanliness == 'Dusty':
        return f'{room}: Dust Surfaces'
    elif cleanliness == 'Clean':
        return f'{room}: Check Weekly'
    else:
        return f'{room}: No Action Needed'



# data

percepts = [
    ('Bedroom', 'Messy'),('Kitchen', 'Filthy'),
    ('Bathroom', 'Dusty'),('Living Room', 'Clean'),
    ('Study Area', 'Very Clean'),('Hallway', 'Dusty')]

# report actions

print("\nHouse Cleaning Agent - Modified Example")

print("=" * 50)


for percept in percepts:
    room, cleanliness = percept
    action = house_cleaning_agent(percept)
    print(f"Room: {room:15} | Status: {cleanliness:12} | Action: {action}")
