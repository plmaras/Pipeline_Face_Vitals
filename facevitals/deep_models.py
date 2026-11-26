"""Neural network definitions (PyTorch), copied from rPPG-Toolbox and tidied.

Source: rPPG-Toolbox (Liu et al., NeurIPS 2023), neural_methods/model/{EfficientPhys,PhysNet}.py.
Licence: Responsible AI Source Code License v1.1 (full text: models/deep/rPPG-Toolbox_LICENSE,
copy it along with this file). The layer names are unchanged so the toolbox's pretrained
.pth weights load directly.

* EfficientPhys (Liu et al., WACV 2023): 2D CNN on frame differences with temporal shift
  modules (TSM) and attention. Input (N*T, 3, 72, 72), output one value per frame.
* PhysNet (Yu et al., BMVC 2019): 3D CNN encoder-decoder. Input (N, 3, T, 72, 72),
  output (N, T). Original note: "Only for research purpose, commercial use is not allowed."

Both were trained in the toolbox to predict the frame-to-frame DIFFERENCE of the pulse
("DiffNormalized" labels); deep.py integrates (cumsum) the output to get the pulse.
"""

from __future__ import annotations

import torch
from torch import nn


# ---------------------------------------------------------------- EfficientPhys
class AttentionMask(nn.Module):
    def forward(self, x):
        xsum = torch.sum(x, dim=(2, 3), keepdim=True)
        return x / xsum * x.shape[2] * x.shape[3] * 0.5


class TSM(nn.Module):
    """Temporal shift: move 1/3 of the channels one frame back and 1/3 one frame forward,
    so a 2D convolution can see neighbouring frames at no extra cost."""

    def __init__(self, n_segment: int = 10, fold_div: int = 3):
        super().__init__()
        self.n_segment, self.fold_div = n_segment, fold_div

    def forward(self, x):
        nt, c, h, w = x.size()
        x = x.view(nt // self.n_segment, self.n_segment, c, h, w)
        fold = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]  # shift left
        out[:, 1:, fold : 2 * fold] = x[:, :-1, fold : 2 * fold]  # shift right
        out[:, :, 2 * fold :] = x[:, :, 2 * fold :]  # not shifted
        return out.view(nt, c, h, w)


class EfficientPhys(nn.Module):
    def __init__(
        self,
        frame_depth: int = 10,
        img_size: int = 72,
        nb_filters1: int = 32,
        nb_filters2: int = 64,
        nb_dense: int = 128,
        dropout1: float = 0.25,
        dropout2: float = 0.5,
    ):
        super().__init__()
        self.TSM_1, self.TSM_2 = TSM(frame_depth), TSM(frame_depth)
        self.TSM_3, self.TSM_4 = TSM(frame_depth), TSM(frame_depth)
        self.motion_conv1 = nn.Conv2d(3, nb_filters1, 3, padding=1)
        self.motion_conv2 = nn.Conv2d(nb_filters1, nb_filters1, 3)
        self.motion_conv3 = nn.Conv2d(nb_filters1, nb_filters2, 3, padding=1)
        self.motion_conv4 = nn.Conv2d(nb_filters2, nb_filters2, 3)
        self.apperance_att_conv1 = nn.Conv2d(nb_filters1, 1, 1)  # (sic) name kept for the weights
        self.attn_mask_1 = AttentionMask()
        self.apperance_att_conv2 = nn.Conv2d(nb_filters2, 1, 1)
        self.attn_mask_2 = AttentionMask()
        self.avg_pooling_1, self.avg_pooling_2, self.avg_pooling_3 = (nn.AvgPool2d(2) for _ in range(3))
        self.dropout_1, self.dropout_2, self.dropout_3 = (nn.Dropout(dropout1) for _ in range(3))
        self.dropout_4 = nn.Dropout(dropout2)
        flat = {36: 3136, 72: 16384, 96: 30976}[img_size]
        self.final_dense_1 = nn.Linear(flat, nb_dense)
        self.final_dense_2 = nn.Linear(nb_dense, 1)
        self.batch_norm = nn.BatchNorm2d(3)

    def forward(self, x):
        """x: (N*T + 1, 3, H, W) standardized frames -> (N*T, 1)."""
        x = self.batch_norm(torch.diff(x, dim=0))  # frame differences = motion/colour change
        d2 = torch.tanh(self.motion_conv2(self.TSM_2(torch.tanh(self.motion_conv1(self.TSM_1(x))))))
        gated1 = d2 * self.attn_mask_1(torch.sigmoid(self.apperance_att_conv1(d2)))
        d4 = self.dropout_1(self.avg_pooling_1(gated1))
        d6 = torch.tanh(self.motion_conv4(self.TSM_4(torch.tanh(self.motion_conv3(self.TSM_3(d4))))))
        gated2 = d6 * self.attn_mask_2(torch.sigmoid(self.apperance_att_conv2(d6)))
        d8 = self.dropout_3(self.avg_pooling_3(gated2))
        d10 = torch.tanh(self.final_dense_1(d8.flatten(1)))
        return self.final_dense_2(self.dropout_4(d10))


# ---------------------------------------------------------------- PhysNet
def _block(c_in: int, c_out: int, kernel, padding) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(c_in, c_out, kernel, stride=1, padding=padding),
                         nn.BatchNorm3d(c_out), nn.ReLU(inplace=True))  # fmt: skip


def _upsample() -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose3d(64, 64, [4, 1, 1], stride=[2, 1, 1], padding=[1, 0, 0]),
                         nn.BatchNorm3d(64), nn.ELU())  # fmt: skip


class PhysNet(nn.Module):
    def __init__(self, frames: int = 128):
        super().__init__()
        self.ConvBlock1 = _block(3, 16, [1, 5, 5], [0, 2, 2])
        self.ConvBlock2 = _block(16, 32, [3, 3, 3], 1)
        self.ConvBlock3 = _block(32, 64, [3, 3, 3], 1)
        for k in range(4, 10):
            setattr(self, f"ConvBlock{k}", _block(64, 64, [3, 3, 3], 1))
        self.upsample, self.upsample2 = _upsample(), _upsample()
        self.ConvBlock10 = nn.Conv3d(64, 1, [1, 1, 1], stride=1, padding=0)
        self.MaxpoolSpa = nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2))
        self.MaxpoolSpaTem = nn.MaxPool3d((2, 2, 2), stride=2)
        self.poolspa = nn.AdaptiveAvgPool3d((frames, 1, 1))

    def forward(self, x):
        """x: (N, 3, T, H, W) diff-normalized frames -> (N, T)."""
        length = x.shape[2]
        x = self.MaxpoolSpa(self.ConvBlock1(x))
        x = self.MaxpoolSpaTem(self.ConvBlock3(self.ConvBlock2(x)))  # time halved
        x = self.MaxpoolSpaTem(self.ConvBlock5(self.ConvBlock4(x)))  # time quartered
        x = self.MaxpoolSpa(self.ConvBlock7(self.ConvBlock6(x)))
        x = self.upsample2(self.upsample(self.ConvBlock9(self.ConvBlock8(x))))  # back to T
        return self.ConvBlock10(self.poolspa(x)).view(-1, length)
