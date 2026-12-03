
from typing import List, Tuple


def rochester_normal_equation(
    points: List[Tuple[float, float]],
    queries: List[float]
):
    n = len(points)
    x_mean = sum(x for x, y in points) / n
    y_mean = sum(y for x, y in points) / n
    numerator = 0.0
    denominator = 0.0
    for x, y in points:
        numerator += (x - x_mean) * (y - y_mean)
        denominator += (x - x_mean) ** 2
    if denominator == 0:
        w1 = 0.0
    else:
        w1 = numerator / denominator
    w0 = y_mean - w1 * x_mean
    predictions = [
        w0 + w1 * q for q in queries
    ]
    return w0, w1, predictions
