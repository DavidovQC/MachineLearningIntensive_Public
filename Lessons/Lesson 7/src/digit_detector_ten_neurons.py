import mnist_loader
import random
import numpy as np

# Must implement softmax
# Must implement cross-entropy
#

# def derivative(f, x, h=1e-5):
#     return (f(x + h) - f(x)) / h


# def gradient(f, point, h=1e-5):
#     grad = np.zeros_like(point)

#     for i in range(len(point)):
#         shifted = point.copy()
#         shifted[i] += h

#         grad[i] = (f(shifted) - f(point)) / h

#     return grad


# def gradient2D(f, point, h=1e-5):
#     grad = np.zeros_like(point)
#     for rows in range(len(point)):
#         for cols in range(len(point[0])):
#             shifted = np.copy(point)
#             shifted[rows, cols] += h
#             grad[rows, cols] = (f(shifted) - f(point)) / h
#     return grad


class DigitDetector:

    def __init__(self):
        # The 784 values are weights for each of the 10 digits

        self.weights = np.random.randn(10, 784)

        # the 10 values are the different biases for each digit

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
    # To be changed to cross-entropy!
    def compute_error(self, weights, biases, x, target):

        a = self.predict(x, weights, biases)
        errorVector = a - target
        error = 0

        for i in range(len(errorVector)):
            error += errorVector[i]**2

        return error  # number for distance from origin in 10 dimensional space

    def train_example(self, x, target, learning_rate):
        target = np.array(target)

        # Forward pass
        # z = wx + b
        z = self.weights @ x + self.biases
        # a = sigma(z)
        a = self.sigmoid(z)

        error = a - target
        # derivative of sigmoid, i.e, dsigmoid/dz = sigma(z) * (1 - sigma(z))
        sigmoid_derivative = a * (1 - a)

        dE_dz = 2 * error * sigmoid_derivative

        gradW = np.outer(dE_dz, x)
        gradB = dE_dz

        self.weights -= learning_rate * gradW
        self.biases -= learning_rate * gradB

        return self.compute_error(self.weights, self.biases, x, target)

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
    training_pairs[:10000],
    epochs=100,
    learning_rate=1
)


score = 0
elts_to_check = 1000


for i in range(elts_to_check):

    x = validation_data[0][i]
    label = validation_data[1][i]

    p = detector.predict(x, detector.weights, detector.biases)

    # print("WE'VE GOT A ", label)
    if (np.argmax(p) == label):

        score += 1


print(
    score / elts_to_check * 100,
    "%",
    "success rate"
)
