total_entries = 750
total_exits = 150

current_crowd = total_entries - total_exits

if current_crowd > 500:
    print("WARNING! High Crowd Detected")
else:
    print("Crowd Level is Normal")