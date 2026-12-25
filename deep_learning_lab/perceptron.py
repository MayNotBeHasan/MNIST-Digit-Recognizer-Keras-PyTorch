"""A single-layer perceptron implemented with Python lists and arithmetic."""


class Perceptron:
    def __init__(self, learning_rate=0.1, epochs=20):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.errors = []

    def predict_one(self, values):
        if len(values) != len(self.weights):
            raise ValueError("Input width must match the number of weights.")
        score = sum(w * x for w, x in zip(self.weights, values)) + self.bias
        return int(score >= 0)

    def fit(self, inputs, targets):
        if not inputs or len(inputs) != len(targets):
            raise ValueError("Provide equally sized, nonempty inputs and targets.")
        self.weights = [0.0] * len(inputs[0])
        self.bias = 0.0
        self.errors = []
        for _ in range(self.epochs):
            mistakes = 0
            for row, target in zip(inputs, targets):
                if target not in (0, 1):
                    raise ValueError("Targets must be 0 or 1.")
                prediction = self.predict_one(row)
                error = target - prediction
                mistakes += int(error != 0)
                for j, value in enumerate(row):
                    self.weights[j] += self.learning_rate * error * value
                self.bias += self.learning_rate * error
            self.errors.append(mistakes)
            if mistakes == 0:
                break
        return self
