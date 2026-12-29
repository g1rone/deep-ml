import math

def softmax(scores: list[float]) -> list[float]:
    result = []
    sm = 0
    for elem in scores:
        sm += math.exp(elem - max(scores))
    
    for elem in scores:
        result.append(math.exp(elem - max(scores)) / sm)

    return result