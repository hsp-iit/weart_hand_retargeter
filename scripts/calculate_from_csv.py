import csv

with open("/home/mfincato-iit.local/weart_hand_retargeter/xhand_sensor_rate_logs/xhand_sensor_rate_jitter_20260930_181442.csv") as file:
    rows = list(csv.DictReader(file))

times = [float(row["time_s"]) for row in rows]
intervals = [
    float(row["interval_ms"])
    for row in rows
    if row["interval_ms"]
]

rate_hz = (len(times) - 1) / (times[-1] - times[0])
gaps_over_30 = [dt for dt in intervals if dt > 30.0]

print("Rate:", rate_hz)
print("Gap massimo:", max(intervals))
print("Gap > 30 ms:", len(gaps_over_30))