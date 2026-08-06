import mnist_loader
import random
import numpy as np


# Goal: Create a classifier that determines what a digit is using a single neuron

# def derivative(f, x, h=1e-5):
#     return (f(x + h) - f(x)) / h


def maxArrayIndex(arr):
    max = arr[0]
    maxIndex = 0
    for i in range(len(arr)):
        if (arr[i] > max):
            max = arr[i]
            maxIndex = i
    return maxIndex


def gradient(f, point, h=1e-5):
    grad = np.zeros_like(point)

    for i in range(len(point)):
        shifted = point.copy()
        shifted[i] += h

        grad[i] = (f(shifted) - f(point)) / h

    return grad


def gradient2D(f, point, h=1e-5):
    grad = np.zeros_like(point)
    for rows in range(len(point)):
        for cols in range(len(point[0])):
            shifted = np.copy(point)
            shifted[rows, cols] += h
            grad[rows, cols] = (f(shifted) - f(point)) / h
    return grad


class DigitDetector:

    def __init__(self):
        # # The 784 values are weights for each of the 10 digits

        self.weights = np.random.randn(10, 784)

        # # the 10 values are the different biases for each digit

        self.biases = np.random.randn(10)

        # self.weights = np.load("weights.npy")
        # self.biases = np.load("biases.npy")

    def sigmoid(self, z):  # dont edit
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, x, weights, biases):

        # z is now a 10x1 matrix representing the probabilities of each digit.
        z = weights @ x + biases
        # 10 dimensional sigmoid vector thing, every value ranges from 0 to 1

        return (self.sigmoid(z))

    # Error as a function of the parameter vector
    def compute_error(self, weights, biases, x, target):

        a = self.predict(x, weights, biases)
        errorVector = a - target
        error = 0

        for i in range(len(errorVector)):
            error += errorVector[i]**2

        return error  # number for distance from origin in 10 dimensional space

    def train_example(self, x, target, learning_rate):
        gradW = gradient2D(  # direction graph is going with respect to weights
            lambda weights: self.compute_error(
                weights, self.biases, x, target),
            self.weights
        )
        gradB = gradient(  # direction graph is going with respect to bias
            lambda biases: self.compute_error(
                self.weights,
                biases,
                x,
                target
            ),
            self.biases
        )

        self.weights -= learning_rate * gradW  # move in the opposite direction
        self.biases -= learning_rate * gradB
        return self.compute_error(  # return new error
            self.weights,
            self.biases,
            x,
            target
        )

    # def train_example(self, x, target, learning_rate):
    #     target = np.array(target)

    #     # Forward pass
    #     # z = wx + b
    #     z = self.weights @ x + self.biases
    #     # a = sigma(z)
    #     a = self.sigmoid(z)

    #     error = a - target
    #     # derivative of sigmoid, i.e, dsigmoid/dz = sigma(z) * (1 - sigma(z))
    #     sigmoid_derivative = a * (1 - a)

    #     dE_dz = 2 * error * sigmoid_derivative

    #     gradW = np.outer(dE_dz, x)
    #     gradB = dE_dz

    #     self.weights -= learning_rate * gradW
    #     self.biases -= learning_rate * gradB

    #     return self.compute_error(self.weights, self.biases, x, target)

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

            print(
                "Epoch:",
                epoch,
                "Error:",
                total_error
            )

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
    training_pairs[:700],
    epochs=10,
    learning_rate=1
)


score = 0
elts_to_check = 1000


for i in range(elts_to_check):

    x = validation_data[0][i]
    label = validation_data[1][i]

    p = detector.predict(x, detector.weights, detector.biases)

    # print("WE'VE GOT A ", label)
    if (maxArrayIndex(p) == label):

        score += 1


print(
    score / elts_to_check * 100,
    "%",
    "success rate"
)


# Currently, gradient_2D function loops over every single entry in self.weights — that's 10 × 784 = 7,840 entries — and for each one it perturbs that one weight, then calls compute_error again to see how the output changed. Same idea for gradient over the 10 biases.
# So per training example, you're calling compute_error (which does a full matrix-vector multiply, weights @ x) about 7,850 times, just to get one gradient step. Each of those calls costs O(784) work (the size of our image x), so the total cost per example is roughly:
# 7,850 parameters × 784 multiply-adds ~ 6.2 million operations

# With backprop:
# 784 × 10 (forward) + 784 × 10 (backward) ≈ 16,000 operations


# def train_example(self, x, target, learning_rate):
#     gradW = gradient2D(  # direction graph is going with respect to weights
#         lambda weights: self.compute_error(weights, self.biases, x, target),
#         self.weights
#     )
#     gradB = gradient(  # direction graph is going with respect to bias
#         lambda biases: self.compute_error(
#             self.weights,
#             biases,
#             x,
#             target
#         ),
#         self.biases
#     )

#     self.weights -= learning_rate * gradW  # move in the opposite direction
#     self.biases -= learning_rate * gradB
#     return self.compute_error(  # return new error
#         self.weights,
#         self.biases,
#         x,
#         target
#     )]

# gradW = np.zeros((10, 784))
# for i in range(10):        # for each neuron
#     for j in range(784):   # for each pixel/weight
#         gradW[i][j] = dE_dz[i] * x[j]
