"""Rotation path diagnostics from the actual ALE increments, in lab coordinates."""
import csv
import json
import math
import sys

def direction_angle(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    cross = [a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3)]
    return math.degrees(math.atan2(math.sqrt(sum(x*x for x in cross)), dot))

def diagnose(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    previous = [0., 0., 0.]
    last_time = 0.
    turns = dict(powered=0., free=0.)
    release = None
    samples = []
    for row in rows:
        phase = row['phase']
        t = float(row['time'])
        w = [float(row['omega_'+axis]) for axis in 'xyz']
        rotation = w if phase == 'powered' else previous
        turns[phase] += math.sqrt(sum(x*x for x in rotation))*(t-last_time)/(2*math.pi)
        if phase == 'free':
            if release is None:
                release = previous
            samples.append((direction_angle(release, w), t))
        previous, last_time = w, t
    return dict(turns=turns,total_turns=sum(turns.values()),max_free_axis_degrees_time=max(samples) if samples else None,final_free_axis_degrees=samples[-1][0] if samples else None)
if __name__ == '__main__':
    print(json.dumps(diagnose(sys.argv[1]),indent=2))
