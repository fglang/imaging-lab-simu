import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from grid1 import grid1
from matplotlib.colors import LogNorm, PowerNorm
import os

# Load data
data = sio.loadmat(os.path.join("data","kspaceRadial.mat"))["data"]
nsamples, nspokes = data.shape[0], data.shape[1]

# a)
# Todo: Generate Trajectory for gridding onto Cartesian grid

r = np.linspace(-0.5, 0.5, nsamples)
theta = np.linspace(0, np.pi, nspokes)
traj = np.zeros((384, 256), dtype="complex128")
for nspoke in range(0, nspokes):
        traj[:, nspoke] = r * np.exp(-1j * theta[nspoke])

plt.plot(traj.real, traj.imag)
plt.title("k-space trajectory")
plt.xlabel("REAL")
plt.ylabel("IMAG")
plt.show()

# b)
# Todo: Perform Regridding without density compensation
kRegrid = grid1(data, traj, nsamples)
img_reg = np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(kRegrid), 0), 1)

plt.imshow(abs(kRegrid), cmap="gist_gray", norm=PowerNorm(0.15))
plt.title("Regridded k-space without density compensation")
plt.axis("off")
plt.show()

plt.imshow(abs(img_reg), cmap="gist_gray")
plt.title("Image without density compensation")
plt.axis("off")
plt.show()

# c)
# Todo: Perform Regridding with density compensation

data_comp = data * abs(np.tile(r,[256, 1])).T
kRegrid_comp = grid1(data_comp, traj, nsamples)
img_reg_comp = np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(kRegrid_comp), 0), 1)

plt.imshow(abs(kRegrid_comp), cmap="gist_gray", norm=PowerNorm(0.15))
plt.title("Regridded k-space with density compensation")
plt.axis("off")
plt.show()

plt.imshow(abs(img_reg_comp), cmap="gist_gray")
plt.title("Image with density compensation")
plt.axis("off")
plt.show()