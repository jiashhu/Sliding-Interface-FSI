"""Rotation path diagnostics from the actual ALE increments, in lab coordinates."""
import csv
import json
import math
import sys

def direction_angle(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    cross = [a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3)]
    return math.degrees(math.atan2(math.sqrt(sum(x*x for x in cross)), dot))
