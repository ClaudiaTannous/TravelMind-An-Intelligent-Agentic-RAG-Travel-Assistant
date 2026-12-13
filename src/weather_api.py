import requests
import json


# Coordinates of supported destinations
CITIES = {
    "barcelona": {
        "latitude": 41.3851,
        "longitude": 2.1734
    },
    "paris": {
        "latitude": 48.8566,
        "longitude": 2.3522
    },
    "rome": {
        "latitude": 41.9028,
        "longitude": 12.4964
    },
    "london": {
        "latitude": 51.5074,
        "longitude": -0.1278
    },
    "amsterdam": {
        "latitude": 52.3676,
        "longitude": 4.9041
    }
}


WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def get_weather(city: str, days_ahead: int = 0):
    """
    Retrieve weather forecasts for a supported city.

    days_ahead:
        0 = Today
        1 = Tomorrow
        2 = Day after tomorrow
        Maximum = 15
    """

    city = city.strip().lower()

    # Validate city
    if city not in CITIES:
        return {
            "error": "Unsupported city",
            "supported_cities": list(CITIES.keys())
        }

    # Validate forecast range
    if type(days_ahead) is not int or not 0 <= days_ahead <= 15:
        return {
            "error": "days_ahead must be between 0 and 15."
        }

    coordinates = CITIES[city]

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_probability_max",
            "wind_speed_10m_max",
            "weather_code"
        ],
        "timezone": "auto",
        "forecast_days": days_ahead + 1
    }

    try:

        response = requests.get(
            WEATHER_URL,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()
        daily = data["daily"]

        weather = {
            "city": city.title(),
            "date": daily["time"][days_ahead],
            "max_temperature_c":
                daily["temperature_2m_max"][days_ahead],

            "min_temperature_c":
                daily["temperature_2m_min"][days_ahead],

            "precipitation_probability_percent":
                daily["precipitation_probability_max"][days_ahead],

            "wind_speed_kmh":
                daily["wind_speed_10m_max"][days_ahead],

            "weather_code":
                daily["weather_code"][days_ahead],

            "source": "Open-Meteo",
            "source_url": response.url
        }

        return weather

    except requests.exceptions.Timeout:

        return {
            "error": "Weather API request timed out."
        }

    except requests.exceptions.RequestException as error:

        return {
            "error": f"Weather API request failed: {error}"
        }

    except (KeyError, IndexError, TypeError, ValueError):

        return {
            "error": "Invalid or incomplete weather response."
        }


if __name__ == "__main__":

    print("========== WEATHER API TEST ==========")

    # Test 1: Today's weather
    print("\nTest 1: Barcelona today")

    print(json.dumps(
        get_weather("Barcelona", 0),
        indent=4
    ))

    # Test 2: Tomorrow's weather
    print("\nTest 2: Paris tomorrow")

    print(json.dumps(
        get_weather("Paris", 1),
        indent=4
    ))

    # Test 3: Unsupported city
    print("\nTest 3: Unsupported city")

    print(json.dumps(
        get_weather("Tokyo", 0),
        indent=4
    ))

    # Test 4: Invalid forecast range
    print("\nTest 4: Invalid forecast range")

    print(json.dumps(
        get_weather("Rome", 30),
        indent=4
    ))