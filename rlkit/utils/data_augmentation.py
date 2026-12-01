"""Crop augmentation retained for the published thesis configurations."""

import torch
import torch.nn.functional as F

import rlkit.torch.pytorch_util as ptu


def random_crop(imgs, padding=4):
    """Random cropping via 2d convolution"""
    n, c, h, w = imgs.shape
    assert c % 3 == 0
    padded = F.pad(imgs, pad=(padding, padding, padding, padding), mode='replicate')
    _, _, h_padded, w_padded = padded.shape

    h_crop_max = h_padded - h + 1
    w_crop_max = w_padded - w + 1
    # reference - group 2d convolution:
    #   [1] https://discuss.pytorch.org/t/how-to-apply-different-kernels-to-each-example-in-a-batch-when-using-convolution/84848/4
    #   [2] https://discuss.pytorch.org/t/convolving-a-2d-kernel-on-each-channel/87328/8
    indices = torch.randint(low=0, high=h_crop_max * w_crop_max, size=(n,))
    onehot = ptu.zeros(n, h_crop_max * w_crop_max)
    onehot[torch.arange(n), indices] = 1
    kernel = onehot.reshape(n, 1, h_crop_max, w_crop_max).repeat(
        1, c, 1, 1).reshape(n * c, 1, h_crop_max, w_crop_max)
    # move batch dim into channels
    padded = padded.view(1, -1, h_padded, w_padded)
    cropped = F.conv2d(padded, kernel, stride=1, padding=0, groups=n * c)
    cropped = cropped.view(n, c, h, w)

    return cropped


AUG_TO_FUNC = {
    'crop': random_crop,
}
