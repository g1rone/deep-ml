import math
def binary_cross_entropy(y_true: list[float], y_pred: list[float], epsilon: float = 1e-15) -> float:
    sm = 0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            sm -= math.log(y_pred[i] + epsilon)
        else:
            sm -= math.log((1 - y_pred[i]) + epsilon)
    return sm / len(y_true)