from typing import Tuple


def kv_cache_accountant(
    b: int, l: int, h: int, d: int, bytes_per_scalar: int, g: int
) -> Tuple[int, int]:

    per_token = 2 * b * l * h * d * bytes_per_scalar

    t_max = g // per_token

    bytes_used = per_token * t_max

    return (t_max, bytes_used)
