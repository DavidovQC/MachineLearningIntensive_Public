import mnist_loader
import random
import numpy as np

# Change to ReLU
# Begin working on architecture for NN with multiple layers.
# TO_DO: Perhaps write a function where users can manually fit a curve using ReLU neurons

# For next time:
# Cross-entropy
# Change ReLU to Softmax
# Rewrite our Neural Net class to include feed_forward, arrays of weights and biases, i.e, multiple layers


class DigitDetector:

    def __init__(self):
        # The 784 values are weights for each of the 10 digits
        self.weights = .001 * np.random.randn(10, 784)

        # outputting 0 within the first few updates (see chat for details/fix).

        # the 10 values are the different biases for each digit
        # Change to 0's
        self.biases = np.zeros(10)

        # self.weights = np.load("weights.npy")
        # self.biases = np.load("biases.npy")

    def relu(self, z):
        return np.maximum(0, z)

    def predict(self, x):
        # z is the 10x1 vector of raw scores for each digit.
        z = self.weights @ x + self.biases
        return self.relu(z)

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

        # Forward pass
        # z = wx + b
        z = self.weights @ x + self.biases
        # a = ReLU(z)
        a = self.relu(z)

        error = a - target
        # derivative of ReLU, i.e., dReLU/dz = 1 if z > 0 else 0
        relu_derivative = (z > 0).astype(float)

        dE_dz = 2 * error * relu_derivative

        gradW = np.outer(dE_dz, x)
        gradB = dE_dz

        self.weights -= learning_rate * gradW
        self.biases -= learning_rate * gradB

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

        np.save("weights.npy", self.weights)
        np.save("biases.npy", self.biases)


training_data, validation_data, test_data = \
    mnist_loader.load_data()


training_pairs = list(zip(
    training_data[0],
    training_data[1]
))


detector = DigitDetector()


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
