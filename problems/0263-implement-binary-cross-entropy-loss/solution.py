import math
def binary_cross_entropy(y_true: list[float], y_pred: list[float], epsilon: float = 1e-15) -> float:
    sm = 0
    for i in range(len(y_true)):
        p = max(epsilon, min(1 - epsilon, y_pred[i]))
        if y_true[i] == 1:
            sm -= math.log(p)
        else:
            sm -= math.log(1 - p)
    return sm / len(y_true)