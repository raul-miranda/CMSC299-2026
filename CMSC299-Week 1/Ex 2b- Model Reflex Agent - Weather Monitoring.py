'''
Model-Based Reflex Agent for Weather Monitoring
'''

# define object and functions

class WeatherMonitoringAgent:

    def __init__(self):
        self.model = {
            'current_location': None,
            'temperature': None,
            'humidity': None,
            'wind_speed': None,
            'readings_history': []
        }
    
    def update_model(self, location, temp, humidity, wind):
        """Update internal model with new sensor readings"""
        self.model['current_location'] = location
        self.model['temperature'] = temp
        self.model['humidity'] = humidity
        self.model['wind_speed'] = wind
        self.model['readings_history'].append({
            'location': location,
            'temp': temp,
            'humidity': humidity,
            'wind': wind
        })

    def decide_action(self, location, temp, humidity, wind_speed):
        """Decide action based on weather model"""
        self.update_model(location, temp, humidity, wind_speed)
        
        if temp > 35 and humidity < 20:
            action = 'Issue Heat & Drought Warning'
        elif temp < 0 and wind_speed > 25:
            action = 'Issue Severe Winter Storm Alert'
        elif humidity > 80 and temp > 25:
            action = 'Issue Flood Risk Warning'
        elif wind_speed > 50:
            action = 'Issue Hurricane Warning'
        else:
            action = 'Monitor Conditions - No Alert'
        
        return action

    def get_summary(self):
        """Provide summary of agent's model"""
        return f"""
Weather Agent Summary:
Current Location: {self.model['current_location']}
Temperature: {self.model['temperature']}°C
Humidity: {self.model['humidity']}%
Wind Speed: {self.model['wind_speed']} km/h
Total Readings: {len(self.model['readings_history'])}
"""

# Agent and sample data

weather_agent = WeatherMonitoringAgent()

weather_data = [
    ('Station_North', 38, 15, 5),   # Hot and dry
    ('Station_South', -2, 60, 30),  # Cold with wind
    ('Station_East', 28, 85, 10),   # Warm and humid
    ('Station_West', 25, 50, 15),   # Moderate conditions
    ('Station_Central', 42, 10, 55),# Extreme heat with hurricane winds
]

# Output

print("\nWeather Monitoring Agent - Modified Example")
print("=" * 50)
for location, temp, humidity, wind in weather_data:
    action = weather_agent.decide_action(location, temp, humidity, wind)
    print(f"Location: {location:15} | Temp: {temp:3}°C | Humidity: {humidity:3}% | Wind: {wind:2} km/h")
    print(f"Action: {action}\n")

print(weather_agent.get_summary())