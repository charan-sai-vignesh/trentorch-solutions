from typing import List, Tuple
import math

def quantization_round_trip(values: List[float], scale: float) -> Tuple[List[int], List[float]]:
    quantized = []
    dequantized = []

    for x in values:
        value = x / scale

        if value >= 0:
            q = math.floor(value + 0.5)
        else:
            q = math.ceil(value - 0.5)

        q = max(-127, min(127, q))

        quantized.append(q)
        dequantized.append(q * scale)

    return quantized, dequantized
