import matplotlib.pyplot as plt
import numpy as np
import math
import scipy.io as sio
import time
from matplotlib.colors import ListedColormap, LogNorm
import cv2
from matplotlib.pyplot import imshow
from scipy.constants import degree
from mpl_toolkits.axes_grid1 import make_axes_locatable


# Reconstruction of array data and computation of coil sensitivities based
# on: a) Adaptive Reconstruction of MRI array data, Walsh et al. Magn Reson
# Med. 2000; 43(5):682-90 and b) Griswold et al. ISMRM 2002: 2410
#
# Input:
# yn: array data to be combined [ny, nx, nc].
# rn: data covariance matrix [nc, nc].
# norm: =1, normalize image intensity
#
# Output:
# cmap: estimated coil sensitivity maps [ny, nx, nc].

def walsh_sens_2d(yn, norm=True, show_Filter=False):

    nc, ny, nx = yn.shape[0], yn.shape[1], yn.shape[2]

    rn = np.eye(nc, nc)

    # find coil with maximum intensity for phase correction
    maxcoil = 0
    temp_sum = 0
    for index, coil in enumerate(yn):
        if abs(sum(sum(coil))) > temp_sum:
            temp_sum = abs(sum(sum(coil)))
            maxcoil = index

    bs1 = 8  # x - blocksize
    bs2 = 8  # y - blocksize
    st = 4  # increase to set interpolation step size

    wsmall = np.zeros((nc, int(math.floor(ny / st)), int(math.floor(nx / st))), "complex128")
    cmapsmall = np.zeros((nc, int(math.floor(ny / st)), int(math.floor(nx / st))), "complex128")

    for x in np.arange(st - 1, nx, st):
        for y in np.arange(st - 1, ny, st):

            ymin1 = max(y - bs1 // 2, 0)
            xmin1 = max(x - bs2 // 2, 0)

            ymax1 = min(y + bs1 // 2, ny) + 1
            xmax1 = min(x + bs2 // 2, nx) + 1

            m1 = []
            for cut in yn[:, ymin1:ymax1, xmin1:xmax1]:
                m1.append(cut.flatten("F"))
            m1 = np.array(m1)

            m = m1 @ m1.conj().T # signal covariance

            v, e = np.linalg.eig(np.linalg.inv(rn) @ m) # eigenvalues, eigenvectors = LA.eig(np.diag((1, 2, 3)))

            ind = np.argmax(v)

            mf = e[:,ind]
            mf = mf / (mf.conj().T @ np.linalg.inv(rn) @ mf)

            # Phase correction based on coil with max intensity

            mf = mf * np.exp(-1j * np.angle(mf[maxcoil]))

            wsmall[:, int(y / st), int(x / st)] = mf

    recon = np.zeros((ny, nx), "complex128")

    wfull = np.zeros((nc, ny, nx), dtype=np.complex64)
    cmap = []

    for i in range(nc):
        wfull[i, :, :] = np.conj(cv2.resize(np.abs(wsmall[i, :, :]), (nx, ny), interpolation=cv2.INTER_LINEAR) * np.exp(1j * cv2.resize(np.angle(wsmall[i, :, :]), (nx, ny), interpolation=cv2.INTER_NEAREST)))

    wfull = np.array(wfull)
    cmap = np.array(cmap)

    if show_Filter:
        for index, imag in enumerate(wfull):
            fig, axs = plt.subplots(1, 2)
            axs[0].imshow(abs(imag))
            axs[0].set_axis_off()
            axs[0].set_title("Adaptive filter")

            axs[1].imshow(abs(imag * yn[index]), cmap="gist_gray")
            axs[1].set_title(f"Channel {index + 1}")
            axs[1].set_axis_off()

            plt.tight_layout()
            plt.show()

    for imag in wfull * yn:
        recon += imag

    # normalization proposed in the abstract by Griswold et al.
    # Griswold, Mark A., et al. "The use of an adaptive reconstruction for array coil sensitivity mapping and intensity normalization." Proceedings of the 10th Scientific Meeting ISMRM (pp. 2410-2410).
    # if norm:
    #     recon = recon * np.squeeze(sum(abs(cmap)))**2

    return recon, cmap

