from typing import List, Tuple


def transformer_residual_check(
    x: Tuple[float, float],
    gamma1: Tuple[float, float],
    beta1: Tuple[float, float],
    eps1: float,
    a_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    c: Tuple[float, float],
    gamma2: Tuple[float, float],
    beta2: Tuple[float, float],
    eps2: float,
    f_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    d: Tuple[float, float],
) -> List[float]:

    def layer_norm(v, gamma, beta, eps):
        mean = (v[0] + v[1]) / 2
        var = ((v[0] - mean) ** 2 + (v[1] - mean) ** 2) / 2
        std = (var + eps) ** 0.5

        return [
            gamma[0] * (v[0] - mean) / std + beta[0],
            gamma[1] * (v[1] - mean) / std + beta[1]
        ]

    norm_x = layer_norm(x, gamma1, beta1, eps1)

    attention = [
        a_matrix[0][0] * norm_x[0] + a_matrix[0][1] * norm_x[1] + c[0],
        a_matrix[1][0] * norm_x[0] + a_matrix[1][1] * norm_x[1] + c[1]
    ]

    u = [
        x[0] + attention[0],
        x[1] + attention[1]
    ]

    norm_u = layer_norm(u, gamma2, beta2, eps2)

    ffn = [
        f_matrix[0][0] * norm_u[0] + f_matrix[0][1] * norm_u[1] + d[0],
        f_matrix[1][0] * norm_u[0] + f_matrix[1][1] * norm_u[1] + d[1]
    ]

    y = [
        u[0] + ffn[0],
        u[1] + ffn[1]
    ]

    return y
