
import csv
import os
from datetime import datetime

# Alert storage location
ALERT_FILE = "data/outputs/crowd_alerts.csv"

# Store previous zone status
previous_status = {}


def check_zone_alerts(zone_counts, zone_statuses):

    global previous_status

    alerts = []

    os.makedirs(os.path.dirname(ALERT_FILE), exist_ok=True)

    for i, status in enumerate(zone_statuses):

        zone_number = i + 1
        previous = previous_status.get(zone_number, "LOW")

        # Generate alert only when zone newly becomes HIGH
        if status == "HIGH" and previous != "HIGH":

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            message = (
                f"HIGH CROWD ALERT: Zone {zone_number} "
                f"has {zone_counts[i]} people!"
            )

            alerts.append(message)

            file_exists = os.path.isfile(ALERT_FILE)

            with open(ALERT_FILE, "a", newline="") as file:

                writer = csv.writer(file)

                if not file_exists:
                    writer.writerow([
                        "Timestamp",
                        "Zone",
                        "People Count",
                        "Alert"
                    ])

                writer.writerow([
                    timestamp,
                    zone_number,
                    zone_counts[i],
                    message
                ])

        previous_status[zone_number] = status

    return alerts
