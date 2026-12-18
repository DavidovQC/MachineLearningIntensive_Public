import tkinter as tk
import numpy as np
from PIL import Image

# Load the saved weights and biases (np.savez names them arr_0, arr_1, ...)
weights_file = np.load("weights.npz")
biases_file = np.load("biases.npz")
weights = [weights_file[f"arr_{i}"] for i in range(len(weights_file.files))]
biases = [biases_file[f"arr_{i}"] for i in range(len(biases_file.files))]


def predict(x):
    a = x

    for w, b in zip(weights[:-1], biases[:-1]):
        a = np.maximum(0, w @ a + b)
    z = weights[-1] @ a + biases[-1]

    # Softmax on the output layer
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)


def to_mnist(pixels):
    # Make the drawing look like an MNIST input: crop to the digit, scale it
    # to fit a 20x20 box, put it in a 28x28 image, and center it by its
    # center of mass.
    rows, cols = np.nonzero(pixels)
    if len(rows) == 0:
        return None

    crop = pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape
    scale = 20 / max(h, w)
    img = Image.fromarray((crop * 255).astype(np.uint8))
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                     Image.LANCZOS)
    digit = np.array(img) / 255

    out = np.zeros((28, 28))
    top = (28 - digit.shape[0]) // 2
    left = (28 - digit.shape[1]) // 2
    out[top:top + digit.shape[0], left:left + digit.shape[1]] = digit

    # Shift so the center of mass is in the middle
    r, c = np.indices(out.shape)
    total = out.sum()
    cy = (r * out).sum() / total
    cx = (c * out).sum() / total
    out = np.roll(out, (round(13.5 - cy), round(13.5 - cx)), axis=(0, 1))

    return out.reshape(784)


CELL = 10  # each of the 28x28 pixels is shown as a 10x10 square

pixels = np.zeros((28, 28))  # the image fed to the network, 0 to 1

root = tk.Tk()
root.title("Draw a digit")

canvas = tk.Canvas(root, width=28 * CELL, height=28 * CELL, bg="black")
canvas.pack()

squares = [[canvas.create_rectangle(c * CELL, r * CELL, (c + 1) * CELL,
                                    (r + 1) * CELL, fill="black", width=0)
            for c in range(28)] for r in range(28)]


def set_pixel(r, c, value):
    if 0 <= r < 28 and 0 <= c < 28 and value > pixels[r, c]:
        pixels[r, c] = value
        gray = int(value * 255)
        canvas.itemconfig(
            squares[r][c], fill=f"#{gray:02x}{gray:02x}{gray:02x}")


def paint(event):
    r, c = event.y // CELL, event.x // CELL
    # Full ink in the pixel under the mouse, half ink around it,
    # so strokes are about as thick as in MNIST
    set_pixel(r, c, 1.0)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        set_pixel(r + dr, c + dc, 0.5)


def predict_button():
    x = to_mnist(pixels)
    if x is None:
        return
    p = predict(x)
    result.config(text=f"Prediction: {np.argmax(p)}")


def clear():
    pixels[:] = 0
    for row in squares:
        for sq in row:
            canvas.itemconfig(sq, fill="black")
    result.config(text="")


canvas.bind("<B1-Motion>", paint)
canvas.bind("<Button-1>", paint)

result = tk.Label(root, text="", font=("Helvetica", 16))
result.pack(pady=5)
tk.Button(root, text="Predict", command=predict_button).pack(
    side=tk.LEFT, padx=10, pady=5)
tk.Button(root, text="Clear", command=clear).pack(
    side=tk.RIGHT, padx=10, pady=5)

root.mainloop()
