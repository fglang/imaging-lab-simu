import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import scipy.io as sio
import os

def get_coil_data():
    data_coil = sio.loadmat(os.path.join("data","rawdata_8ch.mat"))

    data_coil_1 = []
    data_coil_2 = []
    data_coil_3 = []
    data_coil_4 = []
    data_coil_5 = []
    data_coil_6 = []
    data_coil_7 = []
    data_coil_8 = []
    for group in data_coil["data"]:
        temp_1 = []
        temp_2 = []
        temp_3 = []
        temp_4 = []
        temp_5 = []
        temp_6 = []
        temp_7 = []
        temp_8 = []
        for line in group:
            temp_1.append(line[0])
            temp_2.append(line[1])
            temp_3.append(line[2])
            temp_4.append(line[3])
            temp_5.append(line[4])
            temp_6.append(line[5])
            temp_7.append(line[6])
            temp_8.append(line[7])
        data_coil_1.append(temp_1)
        data_coil_2.append(temp_2)
        data_coil_3.append(temp_3)
        data_coil_4.append(temp_4)
        data_coil_5.append(temp_5)
        data_coil_6.append(temp_6)
        data_coil_7.append(temp_7)
        data_coil_8.append(temp_8)

    return np.array([np.array(data_coil_1), np.array(data_coil_2), np.array(data_coil_3), np.array(data_coil_4),
                   np.array(data_coil_5), np.array(data_coil_6), np.array(data_coil_7),
                     np.array(data_coil_8)])

def show_coil_data():
    data_8_coil = get_coil_data()

    # -------------------------------------------------------------- Plot of Chanel 1 to Chanel 8
    fig, axs = plt.subplots(2, 4)
    fig.suptitle("Multichannel")
    axs[0, 0].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[0]), 0), 1)), cmap="gist_gray")
    axs[0, 0].set_title("Channel1")
    axs[0, 0].set_axis_off()

    axs[0, 1].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[1]), 0), 1)), cmap="gist_gray")
    axs[0, 1].set_title("Channel2")
    axs[0, 1].set_axis_off()

    axs[0, 2].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[2]), 0), 1)), cmap="gist_gray")
    axs[0, 2].set_title("Channel3")
    axs[0, 2].set_axis_off()

    axs[0, 3].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[3]), 0), 1)), cmap="gist_gray")
    axs[0, 3].set_title("Channel4")
    axs[0, 3].set_axis_off()

    axs[1, 0].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[4]), 0), 1)), cmap="gist_gray")
    axs[1, 0].set_title("Channel5")
    axs[1, 0].set_axis_off()

    axs[1, 1].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[5]), 0), 1)), cmap="gist_gray")
    axs[1, 1].set_title("Channel6")
    axs[1, 1].set_axis_off()

    axs[1, 2].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[6]), 0), 1)), cmap="gist_gray")
    axs[1, 2].set_title("Channel7")
    axs[1, 2].set_axis_off()

    axs[1, 3].imshow(abs(np.fft.fftshift(np.fft.fftshift(np.fft.ifft2(data_8_coil[7]), 0), 1)), cmap="gist_gray")
    axs[1, 3].set_title("Channel8")
    axs[1, 3].set_axis_off()

    fig.tight_layout()
    plt.draw()

    # -------------------------------------------------------------- Plot of k-Space from Chanel 1 to Chanel 8
    fig, axs = plt.subplots(2, 4)
    fig.suptitle("Multichannel - k-Space [MAGNITUDE]")
    axs[0, 0].imshow(abs(data_8_coil[0]), cmap="gist_gray", norm=LogNorm())
    axs[0, 0].set_title("Channel1")
    axs[0, 0].set_axis_off()

    axs[0, 1].imshow(abs(data_8_coil[1]), cmap="gist_gray", norm=LogNorm())
    axs[0, 1].set_title("Channel2")
    axs[0, 1].set_axis_off()

    axs[0, 2].imshow(abs(data_8_coil[2]), cmap="gist_gray", norm=LogNorm())
    axs[0, 2].set_title("Channel3")
    axs[0, 2].set_axis_off()

    axs[0, 3].imshow(abs(data_8_coil[3]), cmap="gist_gray", norm=LogNorm())
    axs[0, 3].set_title("Channel4")
    axs[0, 3].set_axis_off()

    axs[1, 0].imshow(abs(data_8_coil[4]), cmap="gist_gray", norm=LogNorm())
    axs[1, 0].set_title("Channel5")
    axs[1, 0].set_axis_off()

    axs[1, 1].imshow(abs(data_8_coil[5]), cmap="gist_gray", norm=LogNorm())
    axs[1, 1].set_title("Channel6")
    axs[1, 1].set_axis_off()

    axs[1, 2].imshow(abs(data_8_coil[6]), cmap="gist_gray", norm=LogNorm())
    axs[1, 2].set_title("Channel7")
    axs[1, 2].set_axis_off()

    axs[1, 3].imshow(abs(data_8_coil[7]), cmap="gist_gray", norm=LogNorm())
    axs[1, 3].set_title("Channel8")
    axs[1, 3].set_axis_off()

    fig.tight_layout()
    plt.draw()

    # -------------------------------------------------------------- Plot phase of k-Space from Chanel 1 to Chanel 8
    # fig, axs = plt.subplots(2, 4)
    # fig.suptitle("Multichannel reconstruction - K-Space [PHASE]")
    #
    # axs[0, 0].imshow(np.angle(data_8_coil[0]), cmap="gist_gray")
    # axs[0, 0].set_title("Channel1")
    # axs[0, 0].set_axis_off()
    #
    # axs[0, 1].imshow(np.angle(data_8_coil[1]), cmap="gist_gray")
    # axs[0, 1].set_title("Channel2")
    # axs[0, 1].set_axis_off()
    #
    # axs[0, 2].imshow(np.angle(data_8_coil[2]), cmap="gist_gray")
    # axs[0, 2].set_title("Channel3")
    # axs[0, 2].set_axis_off()
    #
    # axs[0, 3].imshow(np.angle(data_8_coil[3]), cmap="gist_gray")
    # axs[0, 3].set_title("Channel4")
    # axs[0, 3].set_axis_off()
    #
    # axs[1, 0].imshow(np.angle(data_8_coil[4]), cmap="gist_gray")
    # axs[1, 0].set_title("Channel5")
    # axs[1, 0].set_axis_off()
    #
    # axs[1, 1].imshow(np.angle(data_8_coil[5]), cmap="gist_gray")
    # axs[1, 1].set_title("Channel6")
    # axs[1, 1].set_axis_off()
    #
    # axs[1, 2].imshow(np.angle(data_8_coil[6]), cmap="gist_gray")
    # axs[1, 2].set_title("Channel7")
    # axs[1, 2].set_axis_off()
    #
    # axs[1, 3].imshow(np.angle(data_8_coil[7]), cmap="gist_gray")
    # axs[1, 3].set_title("Channel8")
    # axs[1, 3].set_axis_off()
    #
    # fig.tight_layout()
    # plt.draw()

    # -------------------------------------------------------------- Plot phase from Chanel 1 to Chanel 8
    fig, axs = plt.subplots(2, 4)
    fig.suptitle("Multichannel [PHASE]")
    axs[0, 0].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[0])))), cmap="gist_gray")
    axs[0, 0].set_title("Channel1")
    axs[0, 0].set_axis_off()

    axs[0, 1].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[1])))), cmap="gist_gray")
    axs[0, 1].set_title("Channel2")
    axs[0, 1].set_axis_off()

    axs[0, 2].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[2])))), cmap="gist_gray")
    axs[0, 2].set_title("Channel3")
    axs[0, 2].set_axis_off()

    axs[0, 3].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[3])))), cmap="gist_gray")
    axs[0, 3].set_title("Channel4")
    axs[0, 3].set_axis_off()

    axs[1, 0].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[4])))), cmap="gist_gray")
    axs[1, 0].set_title("Channel5")
    axs[1, 0].set_axis_off()

    axs[1, 1].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[5])))), cmap="gist_gray")
    axs[1, 1].set_title("Channel6")
    axs[1, 1].set_axis_off()

    axs[1, 2].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[6])))), cmap="gist_gray")
    axs[1, 2].set_title("Channel7")
    axs[1, 2].set_axis_off()

    axs[1, 3].imshow(np.angle(np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(data_8_coil[7])))), cmap="gist_gray")
    axs[1, 3].set_title("Channel8")
    axs[1, 3].set_axis_off()

    fig.tight_layout()
    plt.draw()

    plt.show()