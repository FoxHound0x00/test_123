import numpy as np
import matplotlib.pyplot as plt

def gen_sine_wave(n_points, freq, phase):
    return np.sin(2 * np.pi * freq * np.linspace(0, 1, n_points) + phase)

def gen_cosine_wave(n_points, freq, phase):
    return np.cos(2 * np.pi * freq * np.linspace(0, 1, n_points) + phase)

def outer_product(a, b):
    return np.outer(a, b)

def svd(matrix):
    u, s, vh = np.linalg.svd(matrix)
    return u, s, vh

def main():
    n_points = 100
    freq = 1
    phase = 0

    wave_1 = gen_sine_wave(n_points, freq, phase)
    wave_2 = gen_sine_wave(n_points, freq, phase)

    wave_3 = gen_cosine_wave(n_points, freq, phase)
    wave_4 = gen_cosine_wave(n_points, freq, phase)

    sine_matrix = outer_product(wave_1, wave_2)
    cosine_matrix = outer_product(wave_3, wave_4)

    print(sine_matrix.shape)
    print(cosine_matrix.shape)

    mat = sine_matrix + cosine_matrix

    u, s, vh = svd(mat)
    print(u.shape)
    print(s.shape)
    print(vh.shape)
    print(mat.shape)

    # plot the matrices
    plt.imshow(sine_matrix)
    plt.show()
    plt.imshow(cosine_matrix)
    plt.show()
    plt.imshow(mat)
    plt.show()

    # plot the svd
    plt.imshow(u)
    plt.show()
    plt.imshow(s)
    plt.show()
    plt.imshow(vh)
    plt.show()

if __name__ == "__main__":
    main()