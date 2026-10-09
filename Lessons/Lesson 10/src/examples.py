s = "abcdef"
s = "abcdef"
s[1:4]


s[0:6:2]
print("blah")
print(s[::-1])

arr = [1, 2, 3, 4]
print(arr[::-1])


arr = [4, 7, 8, 9, 10, 13]

print(arr[1:3])
print(arr[1:4])

print(arr[::-2])


arr1 = [1, 2, 3, 4]
arr2 = [10, 12, 14, 16]

# (14, )
for a, b in zip(arr1, arr2):
    print(a+b)

print(arr1[:-1])
print(arr1[1:])
