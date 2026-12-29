import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    mse_values = []
    for epoch in range(epochs):
        z = features @ initial_weights + initial_bias
        pred = 1 / (1 + np.exp(-z))
        mse = np.mean((pred - labels) ** 2)
        mse_values.append(mse)

        delta = 2 * (pred - labels) * pred * (1 - pred) / len(labels)
        dw = features.T @ delta
        db = np.sum(delta)

        initial_weights -= learning_rate * dw
        initial_bias -= learning_rate * db

    
    return initial_weights, initial_bias, mse_values