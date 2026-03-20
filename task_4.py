import matplotlib.pyplot as plt
import numpy as np
from task_4_data import show_coil_data, get_coil_data
from walsh_sens_2d import walsh_sens_2d

# Show coil data
show_coil_data()

# Load coil data

coil_data = get_coil_data()

# ----------------- orthonormal centered 2D ifft
img = np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(coil_data)))
img = np.sqrt(len(img.flatten())) * img

# ----------------- reconstruct one image from multi-coil data
# Todo: get ny, nx and nc
nx = coil_data.shape[1]
ny = coil_data.shape[2]
nc = coil_data.shape[0]

# a)
# Todo: reconstruct one image with root-sum-of-squares reconstruction (Larson et al)

img_rss = np.sqrt(sum(abs(img)**2))

# b)
# Todo: reconstruct one image with sum over complex reconstructions (false! but why?)

img_soc = np.sum(img, 0)

# c)
# Todo: reconstruct one image with phase sensitive reconstruction (Walsh et al)
# show_Filter = True -> visualizing the adaptive filter per channel
img_walsh, cmap_walsh = walsh_sens_2d(img, show_Filter=True)


# ----------------- plot reconstructed image from multi-coil data

fig, axs = plt.subplots(2, 3)
fig.set_size_inches(13, 9)

axs[0, 1].imshow(abs(img_rss), cmap="gist_gray")
axs[0, 1].set_axis_off()
axs[0, 1].set_title("Multichannel reconstruction - Absolute")

axs[1, 1].imshow(np.angle(img_rss), cmap="gist_gray")
axs[1, 1].set_axis_off()
axs[1, 1].set_title("Multichannel reconstruction - Absolute\n[PHASE]")

axs[0, 0].imshow(abs(img_soc), cmap="gist_gray")
axs[0, 0].set_axis_off()
axs[0, 0].set_title("Multichannel reconstruction - Summation")

axs[1, 0].imshow(np.angle(img_soc), cmap="gist_gray")
axs[1, 0].set_axis_off()
axs[1, 0].set_title("Multichannel reconstruction - Summation\n[PHASE]")

axs[0, 2].imshow(abs(img_walsh), cmap="gist_gray")
axs[0, 2].set_axis_off()
axs[0, 2].set_title("Multichannel reconstruction - Walsh")

axs[1, 2].imshow(np.angle(img_walsh), cmap="gist_gray")
axs[1, 2].set_axis_off()
axs[1, 2].set_title("Multichannel reconstruction - Walsh\n[PHASE]")

plt.show()


