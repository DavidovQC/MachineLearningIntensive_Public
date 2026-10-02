import numpy as np

sizes = [18, 14, 18]
# print(sizes[-1])
# print(sizes[:-1])

# print(sizes[1])
# print(sizes[1:])

# X = [3, 2, 1]
# Y = [4, 5, 6]

# Z = zip(X, Y)

# for z in Z:
#     print(z)

for x, y in zip(sizes[:-1], sizes[1:]):
    print((x, y))
