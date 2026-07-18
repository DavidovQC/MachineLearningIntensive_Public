# def f(x, y):
#     return x ** 2+y ** 2


def f(x, y):
    return x ** 2 + y ** 2

# g = lambda x:  f(x, 2)


def g(x): return f(x, 2)


print(f(3, 2))  # 9 + 4 = 13
print(g(3))  # 9 + 4 = 13
print(g(5))  # 25 + 4 = 29
