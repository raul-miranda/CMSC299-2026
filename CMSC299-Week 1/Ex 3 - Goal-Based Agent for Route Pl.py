''' Ex 3 - Goal-Based Agent for Route Planning'''

# get necessary library

from collections import deque

# Define Object and functions

class GoalBasedAgent:
    def __init__(self, goal):
        self.goal = goal
        self.current_location = None
        self.plan = []

    def perceive(self, location):
        """Perceive current location"""
        self.current_location = location

    def plan_actions(self, map_graph):
        """Plan sequence of actions to reach goal"""
        # Simple breadth-first search
        queue = deque([(self.current_location, [self.current_location])])
        visited = set()
        
        while queue:
            current, path = queue.popleft()
            
            if current == self.goal:
                self.plan = path
                return path
            
            if current in visited:
                continue
            visited.add(current)
            
            if current in map_graph:
                for neighbor in map_graph[current]:
                    if neighbor not in visited:
                        queue.append((neighbor, path + [neighbor]))
        
        return None

# Data

map_graph = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F'],
    'D': ['B'],
    'E': ['B', 'G'],
    'F': ['C'],
    'G': ['E']
}

# Agent

agent = GoalBasedAgent('G')
agent.perceive('A')
plan = agent.plan_actions(map_graph)

# Output

print("\nGoal-Based Agent - Original Example")
print("=" * 50)
print("Current Location: A")
print("Goal: G")
print(f"Plan: {' -> '.join(plan)}")