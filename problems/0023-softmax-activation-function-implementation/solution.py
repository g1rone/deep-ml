import math

def softmax(scores: list[float]) -> list[float]:
    result = []
    sm = 0
    mx = max(scores)
    for elem in scores:
        sm += math.exp(elem - mx)
    
    for elem in scores:
        result.append(math.exp(elem - mx) / sm)

    return result