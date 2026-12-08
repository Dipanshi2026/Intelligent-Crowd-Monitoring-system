
import requests

API_URL = "http://127.0.0.1:8000/api/receive-crowd-data/"


def send_crowd_data(zone_counts, zone_statuses):

    payload = {
        "zone_counts": zone_counts,
        "zone_statuses": zone_statuses
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=3
        )

        if response.status_code == 200:
            print("Crowd data sent to Django successfully!")
        else:
            print("Backend error:", response.text)

    except requests.RequestException as error:
        print("Backend connection error:", error)


def send_movement_data(person_id, from_zone, to_zone):

    payload = {
        "person_id": person_id,
        "from_zone": f"Zone {from_zone}",
        "to_zone": f"Zone {to_zone}"
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/api/receive-movement/",
            json=payload,
            timeout=3
        )

        if response.status_code == 200:
            print("Movement history sent successfully!")

    except requests.RequestException as error:
        print("Movement API connection error:", error)
