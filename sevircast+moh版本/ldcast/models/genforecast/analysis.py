import torch
from torch import nn
from torch.nn import functional as F

from ..nowcast.nowcastsimvp import SimVP_Future_Predictive  # AFNONowcastNetBase,
from ..blocks.resnet import ResBlock3D


class AFNONowcastNetCascade(nn.Module):
    def __init__(self, autoencoders, cascade_depth=4, embed_dim=128):
        super(AFNONowcastNetCascade, self).__init__()
        self.cascade_depth = cascade_depth
        self.resnet = nn.ModuleList()
        self.embed_dim = embed_dim
        ch = self.embed_dim
        self.cascade_dims = [ch]
        for i in range(cascade_depth - 1):
            ch_out = 2 * ch
            self.cascade_dims.append(ch_out)
            self.resnet.append(
                ResBlock3D(ch, ch_out, kernel_size=(1, 3, 3), norm=None)
            )
            ch = ch_out
        input_shape=(4,32,32,32)
        output_shape=(20,32,32,32)
        self.wavetrans = SimVP_Future_Predictive(
            autoencoder=autoencoders,
            shape_in=input_shape,
            shape_out=output_shape,
            hid_S=16,
            hid_T=256,
            N_S=4,
            N_T_in=4,
            N_T_future=20,
            incep_ker=[3, 5, 7, 11],
            groups=8
        )


    def forward(self, x):
        # print("xshape")
        # print(x.shape)
        x = self.wavetrans(x)
        # print("xshapewavetclstmhou")
        # print(x.shape)
        img_shape = tuple(x.shape[-2:])
        cascade = {img_shape: x}
        # for i in range(self.cascade_depth-1):
        #     x = F.avg_pool3d(x, (1,2,2))
        #     x = self.resnet[i](x)
        #     img_shape = tuple(x.shape[-2:])
        #     cascade[img_shape] = x
        cascade[(32, 32)] = x
        return cascade

