import requests
import json
import math


# API configuration
BASE_URL = "https://api.frankfurter.dev/v2/rate"


def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str
):
    """
    Convert an amount between two currencies
    using the Frankfurter exchange rate API.
    """

    # Standardize currency codes
    from_currency = from_currency.strip().upper()
    to_currency = to_currency.strip().upper()

    # Validate amount
    if (
        not isinstance(amount, (int, float))
        or isinstance(amount, bool)
        or not math.isfinite(amount)
        or amount <= 0
    ):
        return {
            "error": "Amount must be a positive number."
        }

    # Validate currency format
    for currency in [from_currency, to_currency]:

        if (
            len(currency) != 3
            or not currency.isascii()
            or not currency.isalpha()
        ):
            return {
                "error": "Use three-letter currency codes."
            }

    # Handle identical currencies
    if from_currency == to_currency:
        return {
            "original_amount": amount,
            "from_currency": from_currency,
            "to_currency": to_currency,
            "exchange_rate": 1.0,
            "converted_amount": round(amount, 2),
            "source": "No conversion required"
        }

    # Construct API request
    url = f"{BASE_URL}/{from_currency}/{to_currency}"

    try:

        response = requests.get(url, timeout=15)

        if response.status_code in (400, 404, 422):
            return {
                "error": "Invalid or unsupported currency pair."
            }

        response.raise_for_status()

        data = response.json()

        exchange_rate = float(data["rate"])

        if not math.isfinite(exchange_rate) or exchange_rate <= 0:
            return {"error": "Invalid exchange rate received."}

        converted_amount = amount * exchange_rate

        return {
            "original_amount": amount,
            "from_currency": from_currency,
            "to_currency": to_currency,
            "exchange_rate": exchange_rate,
            "converted_amount": round(converted_amount, 2),
            "date": data["date"],
            "source": "Frankfurter API",
            "source_url": url
        }

    except requests.exceptions.Timeout:

        return {
            "error": "Currency API request timed out."
        }

    except requests.exceptions.RequestException as error:

        return {
            "error": f"Currency API request failed: {error}"
        }

    except (KeyError, ValueError, TypeError):

        return {
            "error": "Invalid currency API response."
        }


if __name__ == "__main__":

    print("========== CURRENCY API TEST ==========")

    # Test 1: Israeli Shekel to Euro
    print("\nTest 1: 1000 ILS to EUR")

    print(json.dumps(
        convert_currency(1000, "ILS", "EUR"),
        indent=4
    ))

    # Test 2: Euro to Israeli Shekel
    print("\nTest 2: 500 EUR to ILS")

    print(json.dumps(
        convert_currency(500, "EUR", "ILS"),
        indent=4
    ))

    # Test 3: British Pound to Israeli Shekel
    print("\nTest 3: 200 GBP to ILS")

    print(json.dumps(
        convert_currency(200, "GBP", "ILS"),
        indent=4
    ))

    # Test 4: Same currency
    print("\nTest 4: Same currency")

    print(json.dumps(
        convert_currency(100, "EUR", "EUR"),
        indent=4
    ))

    # Test 5: Invalid amount
    print("\nTest 5: Negative amount")

    print(json.dumps(
        convert_currency(-100, "USD", "EUR"),
        indent=4
    ))

    # Test 6: Invalid currency
    print("\nTest 6: Invalid currency")

    print(json.dumps(
        convert_currency(100, "XYZ", "EUR"),
        indent=4
    ))