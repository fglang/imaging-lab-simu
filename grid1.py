import numpy as np

def grid1(d, k, n):
    # d -- k-space data
    # k -- k-trajectory, scaled -0.5 to 0.5
    # n -- image size

    d = d.flatten(order="F")
    k = k.flatten(order="F")

    # cconvert k-space samples to matrix indices
    nx = (n / 2) + n * k.real
    ny = (n / 2) + n * k.imag

    # zero out output array
    m = np.zeros((n, n), "complex128")

    for lx in range(-1, 2):
        for ly in range(-1, 2):
            # find nearest samples
            nxt = np.round(nx + lx, decimals=0)
            nyt = np.round(ny + ly, decimals=0)

            # compute weighting for triangular kernel
            kwx = 1 - abs(nx-nxt)
            kwy = 1 - abs(ny-nyt)

            # map samples outside the matrix to the edges
            for index, element in enumerate(kwx):
                if element < 0:
                    kwx[index] = 0

            for index, element in enumerate(kwy):
                if element < 0:
                    kwy[index] = 0

            for index, element in enumerate(nxt):
                if element > n-1:
                    nxt[index] = n-1
                if element < 0:
                    nxt[index] = 0

            for index, element in enumerate(nyt):
                if element > n-1:
                    nyt[index] = n-1
                if element < 0:
                    nyt[index] = 0

            # use of a sparse matrix to turn k-space trajectory into 2D matrix
            sparse_matrix = np.zeros((n, n), "complex128")
            for index, data in enumerate(nxt):
                sparse_matrix[int(data)][int(nyt[index])] += d[index] * kwx[index] * kwy[index]

            m += sparse_matrix

    # zero out edge samples
    m[:, 0] = 0
    m[:, n-1] = 0
    m[0, :] = 0
    m[n-1, :] = 0

    return m
