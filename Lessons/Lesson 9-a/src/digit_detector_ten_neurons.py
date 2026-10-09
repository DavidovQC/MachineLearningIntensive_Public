import mnist_loader
import random
import numpy as np


class DigitDetector:

    def __init__(self, hidden_layers=[]):
        # e.g. hidden_layers=[64, 32] gives 784 -> 64 -> 32 -> 10
        sizes = [784] + list(hidden_layers) + [10]

        # One weight matrix and one bias vector per layer
        # (scaled by sqrt(2/n_in) instead of .001 so signals don't vanish with more layers)
        # self.weights = [np.zeros((n_out, n_in))
        #                 for n_in, n_out in zip(sizes[:-1], sizes[1:])]
        self.weights = [np.random.randn(n_out, n_in) * np.sqrt(2 / n_in)
                        for n_in, n_out in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(n_out) for n_out in sizes[1:]]

    def relu(self, z):
        return np.maximum(0, z)

    def predict(self, x):
        a = x
        for w, b in zip(self.weights, self.biases):
            a = self.relu(w @ a + b)
        return a

    # Error as a function of the parameter vector
    # To be changed to cross-entropy!
    def compute_error(self, x, target):
        a = self.predict(x)
        errorVector = a - target
        error = 0

        for i in range(len(errorVector)):
            error += errorVector[i] ** 2

        return error  # number for distance from origin in 10 dimensional space

    def train_example(self, x, target, learning_rate):
        target = np.array(target)

        # Forward pass (save every layer's z and a for the backward pass)
        a = x
        activations = [x]
        zs = []
        for w, b in zip(self.weights, self.biases):
            z = w @ a + b
            a = self.relu(z)
            zs.append(z)
            activations.append(a)

        error = a - target
        # derivative of ReLU, i.e., dReLU/dz = 1 if z > 0 else 0
        relu_derivative = (zs[-1] > 0).astype(float)

        dE_dz = 2 * error * relu_derivative

        # Backward pass, from the last layer to the first
        for l in reversed(range(len(self.weights))):
            gradW = np.outer(dE_dz, activations[l])
            gradB = dE_dz

            # dE_dz for the previous layer (must use weights before they're updated)
            if l > 0:
                dE_dz = (self.weights[l].T @ dE_dz) * \
                    (zs[l - 1] > 0).astype(float)

            self.weights[l] -= learning_rate * gradW
            self.biases[l] -= learning_rate * gradB

        return self.compute_error(x, target)

    # Stochastic Gradient Descent
    def SGD(self, training_data, epochs, learning_rate):

        for epoch in range(epochs):

            random.shuffle(training_data)  # shuffle the data

            total_error = 0  # keep track of error

            for x, digit in training_data:  # for each picture and digit in the data

                # target = 1 if digit == 0 else 0
                target = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                target[digit] = 1  # set the target digit to be 1

                total_error += self.train_example(  # add to total error
                    x,
                    target,
                    learning_rate
                )

            print("Epoch:", epoch, "Error:", total_error)

        np.savez("weights.npz", *self.weights)
        np.savez("biases.npz", *self.biases)


training_data, validation_data, test_data = \
    mnist_loader.load_data()


training_pairs = list(zip(
    training_data[0],
    training_data[1]
))


# list of hidden layer sizes, [] = no hidden layers
detector = DigitDetector([13, 13])


detector.SGD(
    training_pairs[:30000],
    epochs=15,
    learning_rate=.001
)


score = 0
elts_to_check = 10000

print(len(training_pairs))

for i in range(elts_to_check):

    x = validation_data[0][i]
    label = validation_data[1][i]

    p = detector.predict(x)

    if (np.argmax(p) == label):

        score += 1


print(
    score / elts_to_check * 100,
    "%",
    "success rate"
)
