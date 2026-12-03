
from typing import List, Tuple


def distributed_gradient_reducer(
    theta: List[float],
    eta: float,
    workers: List[Tuple[int, List[float]]]
):
    total_samples = sum(n for n, _ in workers)

    d = len(theta)
    global_gradient = [0.0] * d

    for n, gradient in workers:
        for j in range(d):
            global_gradient[j] += n * gradient[j]

    global_gradient = [
        g / total_samples for g in global_gradient
    ]

    updated_theta = [
        theta[j] - eta * global_gradient[j]
        for j in range(d)
    ]

    return global_gradient, updated_theta
