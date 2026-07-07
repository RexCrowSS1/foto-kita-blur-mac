from math import hypot


def distance_2d(a, b):
    return hypot(a.x - b.x, a.y - b.y)
