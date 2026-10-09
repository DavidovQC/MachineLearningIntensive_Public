import mnist_loader
import random
import numpy as np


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


def gradient(f, point, h=1e-5):  # dont edit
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
        # The 784 values are weights for each of the 10 digits
        # first layer has 784 perceptrons, each ranging from 0 to 1.
        # 2nd layer has 10 perceptrons
        # output has 10 perceptrons, being the probabilities
        # from 784 1st layer to 10 2nd layer (note its in reverse)
        self.weights1 = np.random.randn(10, 784)
        # from 10 2nd layer to 10 output (reverse again)
        self.weights2 = np.random.randn(10, 10)
        # self.weights1 = np.load("weights1.npy")
        # self.weights2 = np.load("weights2.npy")
        # self.biases1 = np.load("biases1.npy")
        # self.biases2 = np.load("biases2.npy")
        # the 10 values are the different biases for each digit
        self.biases1 = np.random.randn(10)  # 2nd layer
        self.biases2 = np.random.randn(10)  # output

    def normalize(self, arr):
        sum = 0
        for x in arr:
            sum += x

        return arr/sum

    def sigmoid(self, z):  # dont edit
        return 1.0 / (1.0 + np.exp(-z))

    # x is a 784*1 matrix, weights 1 is a 10x784 matrix, biases 1 is a 10*1 matrix
    def predict1(self, x, weights1, biases1):
        # w*x will be a 10x1 dimensional matrix...
        # z is now a 10*1 matrix representing the probabilities at the second layer.
        z = weights1 @ x + biases1
        # 10 dimensional sigmoid vector thing, every value ranges from 0 to 1
        return self.sigmoid(z)

    def predict2(self, x, weights1, biases1, weights2, biases2):
        # layer2 is a 10x1 matrix, weights 2 is a 10x10 matrix, biases 1 is a 10*1 matrix
        layer2 = self.predict1(x, weights1, biases1)
        # w*x will be a 10x1 dimensional matrix...
        # z is now a 10*1 matrix representing the probabilities at the second layer.
        z = weights2 @ layer2 + biases2
        # 10 dimensional sigmoid vector thing, every value ranges from 0 to 1
        return self.sigmoid(z)

    # Error as a function of the parameter vector

    # target is a 10x1 matrix
    def compute_error(self, x, weights1, biases1, weights2, biases2, target):

        a = self.predict2(x, weights1, biases1, weights2,
                          biases2)  # 10*1 matrix

        errorVector = a - target  # still 10x1
        error = 0

        for i in range(len(errorVector)):
            error += errorVector[i]**2

        return error  # number for distance from origin in 10 dimensional space

    # x is a picture, target is the output (1 if the picture is of a 0, 0 if it is a picture of a 1, 2, 3... or 9), learning_rate can range from 1 to 0.1

    def train_example(self, x, target, learning_rate):

        # gradW11 = gradient2D( #direction graph is going with respect to weights
        #    lambda weights: self.compute_error(x, weights, self.biases1, self.weights2, self.biases2, target),
        #    self.weights1
        # ) #10x784, x is 784x1
        gradB1 = gradient(  # direction graph is going with respect to bias
            lambda biases: self.compute_error(
                x, self.weights1, biases, self.weights2, self.biases2, target),
            self.biases1
        )
        # grad b1 is dE/db1=dE/d(w1x+b1)*d(w1x+b1)/db1=dE/d(w1x+b1), grad W1 is dE/dw_1=dE/d(w1x+b1)*d(w1x+b1)/dw1=dE/d(w1x+b1)*x
        # therefore, (dE/db1)*x=dE/dw_1

        # gradB1 should be 10x1 matrix, 10x1*784x1 doesnt work to create 10x784, we need some kind of matrix outer product?
        # np.outer works somehow, not sure the exact algorithm used though...
        gradW1 = np.outer(gradB1, x)
        gradW2 = gradient2D(  # direction graph is going with respect to weights
            lambda weights: self.compute_error(
                x, self.weights1, self.biases1, weights, self.biases2, target),
            self.weights2
        )
        gradB2 = gradient(  # direction graph is going with respect to bias
            lambda biases: self.compute_error(
                x, self.weights1, self.biases1, self.weights2, biases, target),
            self.biases2
        )
        # z= self.weights1 @ x + self.biases1 #this is 10x1
        # y = self.weights2 @ z + self.biases2
        # gradW2 = np.outer(gradB2, z) #gradB2 is 10x1, z is 10x1, so the supposed outer product should be used
        # let z=w1*x + b1, then thats 10x1, and w2 is 10x10, so we can do y=w2*z+b2,
        # then dE/db2=dE/dy*dy/db2=dE/dy, and dE/dw2=dE/dy*dy/dw2=dE/dy*z,
        # so we get dE/db2*z=dE/dw2

        self.weights1 -= learning_rate * gradW1  # move in the opposite direction
        self.biases1 -= learning_rate * gradB1
        self.weights2 -= learning_rate * gradW2
        self.biases2 -= learning_rate * gradB2
        return self.compute_error(  # return new error
            x,
            self.weights1,
            self.biases1,
            self.weights2,
            self.biases2,
            target
        )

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

            np.save("weights1.npy", self.weights1)
            np.save("weights2.npy", self.weights2)
            np.save("biases1.npy", self.biases1)
            np.save("biases2.npy", self.biases2)


training_data, validation_data, test_data = \
    mnist_loader.load_data()


training_pairs = list(zip(
    training_data[0],
    training_data[1]
))


detector = DigitDetector()

# SGD -> train example -> dE/dw_1, dE/db_1, dE/dw_2, dE/db_2
detector.SGD(
    training_pairs[:10000],
    epochs=10,
    learning_rate=.1
)


score = 0
numberScores = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
elts_to_check = 1000


for i in range(elts_to_check):

    x = validation_data[0][i]
    label = validation_data[1][i]

    p = detector.predict2(x, detector.weights1, detector.biases1,
                          detector.weights2, detector.biases2)

    print("WE'VE GOT A ", label)
    if (maxArrayIndex(p) == label):
        print("SUCCESSFUL PREDICTION!")
        score += 1
        numberScores[label] += 1
    else:
        print("FAILURE :(")

    print("Probability of being a ", label, ": ", p[label] * 100, "%")
    print("Actual digit:", label)


print(
    score / elts_to_check * 100,
    "%",
    "success rate"
)
print("")
print("Number Scores: ", numberScores)
