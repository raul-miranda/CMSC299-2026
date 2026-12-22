'''Ex 3b - Goal-Based Agent for University Campus Navigation'''

from collections import deque   #BFS method

# define object and functions

class CampusNavigationAgent:
    def __init__(self, goal):
        self.goal = goal
        self.current_location = None
        self.path = []
        self.distance_traveled = 0

    def perceive_location(self, location):
        """Perceive current campus location"""
        self.current_location = location

    def find_optimal_path(self, campus_map):
        """Find shortest path to goal using BFS"""
        if self.current_location not in campus_map:
            return None, 0
        
        queue = deque([(self.current_location, [self.current_location], 0)])
        visited = set()
        
        while queue:
            current, path, distance = queue.popleft()
            
            if current == self.goal:
                self.path = path
                self.distance_traveled = distance
                return path, distance
            
            if current in visited:
                continue
            visited.add(current)
            
            if current in campus_map:
                for neighbor, dist in campus_map[current].items():
                    if neighbor not in visited:
                        queue.append((neighbor, path + [neighbor], distance + dist))
        
        return None, 0

    def display_navigation_info(self):
        """Display navigation information"""
        print(f"Starting Point: {self.current_location}")
        print(f"Destination: {self.goal}")
        print(f"Route: {' -> '.join(self.path)}")
        print(f"Total Distance: {self.distance_traveled} minutes walking time")

# data: buildings and distances

university_campus = {
    'Main_Gate': {'Administration': 5, 'Library': 8},
    'Administration': {'Main_Gate': 5, 'Science_Building': 7, 'Library': 3},
    'Library': {'Main_Gate': 8, 'Administration': 3, 'Cafeteria': 6},
    'Science_Building': {'Administration': 7, 'Lab_Complex': 4},
    'Lab_Complex': {'Science_Building': 4, 'Parking': 10},
    'Cafeteria': {'Library': 6, 'Student_Center': 4},
    'Student_Center': {'Cafeteria': 4, 'Parking': 5},
    'Parking': {'Lab_Complex': 10, 'Student_Center': 5}
}

# sample navigation route

destinations = [
    ('Main_Gate', 'Science_Building'),
    ('Student_Center', 'Lab_Complex'),
    ('Cafeteria', 'Administration')
]

# output

print("\nCampus Navigation Agent - Modified Example")
print("=" * 50)
for start, goal in destinations:
    campus_agent = CampusNavigationAgent(goal)
    campus_agent.perceive_location(start)
    campus_agent.find_optimal_path(university_campus)
    campus_agent.display_navigation_info()
    print("-" * 50)