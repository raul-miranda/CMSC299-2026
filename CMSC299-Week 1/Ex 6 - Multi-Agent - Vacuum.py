
'''Agent Type 7: Multi-Agent: Vacuum cleaner

Here we again modify the simple reflex agent to vacuum a room only when there are no people 
in the room, determined by a percept that detects people. 
The changes are: expanded percept: (Location, DirtStatus, PeoplePresent). 
Environment coordination: the environment manages the state of the rooms, the vacuum position, 
and the independent movement of people in the rooms.  
Safety constraints: the cleaner agent maps any percept containing PeoplePresent (true) 
to a safe state (NoOp).
'''

import random

# Define Actions
CLEANER_ACTIONS = ["Suck", "Left", "Right", "NoOp"]
PERSON_ACTIONS = ["Move_A", "Move_B", "Stay"]

class MultiAgentEnvironment:
    def __init__(self):
        # Environment state: Location maps to [DirtStatus, PeoplePresent]
        self.state = {
            'A': {'Dirty': True, 'People': False},
            'B': {'Dirty': False, 'People': True}  # Person starts in Room B
        }
        self.cleaner_location = 'A' # Cleaner starts in Room A

    def get_cleaner_percept(self):
        # The cleaner senses its own location, dirt status, and if people are there
        loc = self.cleaner_location
        status = "Dirty" if self.state[loc]['Dirty'] else "Clean"
        people_present = self.state[loc]['People']
        return (loc, status, people_present)

    def get_person_percept(self):
        # A simple person agent might just randomly move regardless of status
        return [key for key in self.state.keys()]

    def step(self, cleaner_action, person_action):
        print(f"Actions taken -> Cleaner: {cleaner_action} | Person: {person_action}")
        
        # 1. Resolve Person Agent actions first
        if person_action == "Move_A":
            self.state['B']['People'] = False
            self.state['A']['People'] = True
        elif person_action == "Move_B":
            self.state['A']['People'] = False
            self.state['B']['People'] = True
        
        # 2. Resolve Cleaner Agent actions (subject to safety constraints)
        current_loc = self.cleaner_location
        
        # Safety enforcement: If cleaner ignores the person sensor, env prevents action
        if self.state[current_loc]['People'] and cleaner_action in ["Suck", "Left", "Right"]:
            print(f"SAFETY BLOCK: Cleaner tried to {cleaner_action} but a person is in Room {current_loc}!")
            cleaner_action = "NoOp"

        if cleaner_action == "Suck":
            self.state[current_loc]['Dirty'] = False
        elif cleaner_action == "Left":
            self.cleaner_location = 'A'
        elif cleaner_action == "Right":
            self.cleaner_location = 'B'

    def display_status(self):
        print(f"Environment Status -> Room A: [Dirty={self.state['A']['Dirty']}, People={self.state['A']['People']}] | Room B: [Dirty={self.state['B']['Dirty']}, People={self.state['B']['People']}] | Cleaner is at: {self.cleaner_location}")
        print("-" * 90)


# ==================== AGENT DEFINITIONS ====================

def multi_agent_reflex_cleaner(percept):
    location, status, people_present = percept
    
    # Priority Rule: Safety first
    if people_present:
        return "NoOp"
    
    # Standard Reflex rules if room is empty
    if status == "Dirty":
        return "Suck"
    elif location == 'A':
        return "Right"
    else:
        return "Left"

def person_agent():
    # Simple randomized behavioral agent simulating a human walking around rooms
    return random.choice(PERSON_ACTIONS)


# ==================== SIMULATION RUN ====================

env = MultiAgentEnvironment()
print("Initial State:")
env.display_status()

# Simulate 5 time steps of interaction
for step_num in range(1, 6):
    print(f"--- Time Step {step_num} ---")
    
    # 1. Gather percepts
    cleaner_percept = env.get_cleaner_percept()
    print(f"Cleaner Percept: {cleaner_percept}")
    
    # 2. Determine actions
    c_action = multi_agent_reflex_cleaner(cleaner_percept)
    p_action = person_agent()
    
    # 3. Apply actions to environment
    env.step(c_action, p_action)
    
    # 4. View results
    env.display_status()
