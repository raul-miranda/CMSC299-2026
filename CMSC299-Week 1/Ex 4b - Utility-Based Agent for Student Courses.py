'''Ex 4b - Utility-Based Agent for Student Course Selection

Purpose: Create a utility-based agent that helps students select courses:

Courses: Data Science 101, Database Systems, AI Fundamentals, Web Development, Cloud Computing
Evaluation Factors:
    GPA Potential (0-100)
    Student Interest Level (0-100)
    Workload (0-100, inverted)
    Schedule Compatibility (0-100)
Weighted Preferences: Student assigns weights (e.g., 40% GPA, 30% Interest, 20% Workload, 10% Schedule)
Output: Ranked list of courses with utility scores
'''

# define object and functions

class CourseSelectionAgent:
    def __init__(self, student_preferences):
        # set initial conditions
        self.preferences = student_preferences  # weights for different factors
        self.courses_database = {}

    def calculate_course_utility(self, course_data):
        """
        Calculate overall utility of a course based on:
        - GPA impact (0-100)
        - Interest level (0-100)
        - Workload (0-100, lower is better)
        - Schedule compatibility (0-100)
        """
        gpa_impact = course_data['gpa_potential']
        interest = course_data['interest_level']
        workload = 100 - course_data['workload']  # invert workload
        schedule = course_data['schedule_fit']

        # Weighted utility calculation
        utility = (
            self.preferences['gpa_weight'] * gpa_impact +
            self.preferences['interest_weight'] * interest +
            self.preferences['workload_weight'] * workload +
            self.preferences['schedule_weight'] * schedule
        ) / sum(self.preferences.values())
        
        return utility

    def rank_courses(self, available_courses):
        """Rank courses by utility"""
        course_utilities = {}
        for course_name, course_data in available_courses.items():
            utility = self.calculate_course_utility(course_data)
            course_utilities[course_name] = utility
        
        # Sort by utility in descending order
        ranked = sorted(course_utilities.items(), 
                       key=lambda x: x[1], reverse=True)
        return ranked

    def recommend_courses(self, available_courses, num_to_select=4):
        """Recommend top N courses"""
        ranked = self.rank_courses(available_courses)
        recommendations = ranked[:num_to_select]
        return recommendations

# data

available_courses = {
    'Data_Science_101': {
        'gpa_potential': 85,
        'interest_level': 90,
        'workload': 70,
        'schedule_fit': 80
    },
    'Database_Systems': {
        'gpa_potential': 88,
        'interest_level': 75,
        'workload': 85,
        'schedule_fit': 70
    },
    'AI_Fundamentals': {
        'gpa_potential': 92,
        'interest_level': 95,
        'workload': 75,
        'schedule_fit': 85
    },
    'Web_Development': {
        'gpa_potential': 80,
        'interest_level': 60,
        'workload': 65,
        'schedule_fit': 90
    },
    'Cloud_Computing': {
        'gpa_potential': 87,
        'interest_level': 85,
        'workload': 72,
        'schedule_fit': 75
    }
}

# Student preferences (weights)
student_prefs = {
    'gpa_weight': 0.4,
    'interest_weight': 0.3,
    'workload_weight': 0.2,
    'schedule_weight': 0.1
}

# agent and recommendations

course_agent = CourseSelectionAgent(student_prefs)
recommendations = course_agent.recommend_courses(available_courses, num_to_select=5)

# output

print("\nCourse Selection Agent - Modified Example")
print("=" * 50)
print("Recommended Courses (Ranked by Utility):")
print("-" * 50)
for rank, (course, utility) in enumerate(recommendations, 1):
    print(f"{rank}. {course:25} | Utility Score: {utility:.2f}")