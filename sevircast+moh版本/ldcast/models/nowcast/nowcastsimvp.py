import torch
from torch import nn
from ..nowcast.modules import ConvSC, Inception


def stride_generator(N, reverse=False):
    strides = [1, 2] * 10
    if reverse:
        return list(reversed(strides[:N]))
    else:
        return strides[:N]


class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S):
        super(Encoder, self).__init__()
        strides = stride_generator(N_S)
        self.enc = nn.Sequential(
            ConvSC(C_in, C_hid, stride=strides[0]),
            *[ConvSC(C_hid, C_hid, stride=s) for s in strides[1:]]
        )

    def forward(self, x):  # B*4, 3, 128, 128
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1


class Decoder(nn.Module):
    def __init__(self, C_hid, C_out, N_S):
        super(Decoder, self).__init__()
        strides = stride_generator(N_S, reverse=True)
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, stride=s, transpose=True) for s in strides[:-1]],
            ConvSC(2 * C_hid, C_hid, stride=strides[-1], transpose=True)
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1=None):
        for i in range(0, len(self.dec) - 1):
            hid = self.dec[i](hid)
        Y = self.dec[-1](torch.cat([hid, enc1], dim=1))
        Y = self.readout(Y)
        return Y


class Mid_Xnet_Future_Predictive(nn.Module):
    def __init__(self, channel_in, channel_hid, N_T_in, N_T_future, incep_ker=[3, 5, 7, 11], groups=8):
        super(Mid_Xnet_Future_Predictive, self).__init__()
        self.N_T_in = N_T_in  # 输入时间步数 (4)
        self.N_T_future = N_T_future  # 未来预测时间步数 (20)

        # 编码器：处理输入的4帧历史数据
        enc_layers = []
        # 第一层：从输入通道到隐藏通道
        enc_layers.append(Inception(channel_in, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups))
        # 中间层：处理时间信息
        for i in range(1, N_T_in):
            enc_layers.append(Inception(channel_hid, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups))

        self.enc = nn.Sequential(*enc_layers)

        # 历史特征融合层：将4帧的特征融合成一个综合特征
        self.history_fusion = nn.Sequential(
            nn.Conv2d(channel_hid, channel_hid * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel_hid * 2, channel_hid, 3, padding=1),
            nn.ReLU()
        )

        # 时间预测器：从融合的历史特征预测未来帧特征
        self.temporal_predictor = nn.Sequential(
            nn.Conv2d(channel_hid, channel_hid * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel_hid * 2, channel_hid, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel_hid, channel_hid, 1)
        )

        # 特征细化器：为每个预测帧细化特征
        self.feature_refiner = nn.Sequential(
            nn.Conv2d(channel_hid, channel_hid, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel_hid, channel_hid, 3, padding=1)
        )

        # 输出投影层：将隐藏特征映射回输入特征维度
        # channel_in = T_in * hid_S，我们需要输出 hid_S 的维度
        self.output_projection = nn.Conv2d(channel_hid, channel_in // N_T_in, 1)

    def forward(self, x):
        B, T_in, C, H, W = x.shape  # T_in = 4, C = hid_S
        x = x.reshape(B, T_in * C, H, W)  # channel_in = T_in * C

        # 编码输入的4帧历史数据
        z = x
        encoded_features = []
        for i in range(self.N_T_in):
            z = self.enc[i](z)
            encoded_features.append(z)

        # 融合历史特征 - 将4帧的最终编码特征融合
        history_feature = encoded_features[-1]  # 使用最后的编码特征
        fused_feature = self.history_fusion(history_feature)

        # 预测未来20帧的特征
        future_features = []
        current_feature = fused_feature

        for i in range(self.N_T_future):
            # 使用时间预测器预测下一帧特征
            current_feature = self.temporal_predictor(current_feature)
            # 细化特征
            refined_feature = self.feature_refiner(current_feature)
            # 投影到输出维度
            output_feature = self.output_projection(refined_feature)  # 输出 C 通道
            future_features.append(output_feature)

        # 将未来特征重组为标准格式
        output = torch.stack(future_features, dim=1)  # B, T_future, C, H, W
        y = output.reshape(B, self.N_T_future, C, H, W)

        return y


class SimVP_Future_Predictive(nn.Module):
    def __init__(self, autoencoder, shape_in, shape_out, hid_S=16, hid_T=256, N_S=4, N_T_in=4, N_T_future=20,
                 incep_ker=[3, 5, 7, 11], groups=8):
        super(SimVP_Future_Predictive, self).__init__()
        self.autoencoder = autoencoder
        T_in, C, H, W = shape_in  # 输入形状: (4, C, H, W) - 历史4帧
        T_future, C_out, H_out, W_out = shape_out  # 输出形状: (20, C, H, W) - 未来20帧

        assert C == C_out and H == H_out and W == W_out, "输入输出的空间和通道维度必须相同"

        self.T_in = T_in
        self.T_future = T_future

        self.enc = Encoder(C, hid_S, N_S)
        self.hid = Mid_Xnet_Future_Predictive(T_in * hid_S, hid_T, N_T_in, N_T_future, incep_ker, groups)
        self.dec = Decoder(hid_S, C, N_S)

    def forward(self, x_raw):
        # 使用自编码器编码输入
        z = self.autoencoder[0].encode(x_raw)[0]
        # x_raw = z.permute(0, 2, 1, 3, 4).contiguous()  # 确保内存连续
        # B, T_in, C, H, W = x_raw.shape  # B, 4, C, H, W

        # # 编码输入的4帧历史数据
        # x = x_raw.view(B * T_in, C, H, W)  # B*4, C, H, W
        # embed, skip = self.enc(x)  # embed: B*4, C_, H_, W_

        # _, C_, H_, W_ = embed.shape
        # z = embed.view(B, T_in, C_, H_, W_)  # B, 4, C_, H_, W_

        # # 中间网络：4帧历史 -> 20帧未来特征预测
        # future_hid = self.hid(z)  # B, 20, C_, H_, W_

        # # 解码未来20帧
        # future_hid_flat = future_hid.reshape(B * self.T_future, C_, H_, W_)  # B*20, C_, H_, W_

        # # 为每一帧解码时使用skip连接
        # # 由于我们预测的是未来帧，使用最后一个输入帧的skip特征作为参考
        # # skip shape: (B*T_in, C_skip, H_skip, W_skip)，取每个batch的最后一帧
        # skip_indices = torch.arange(B, device=skip.device) * T_in + (T_in - 1)  # 每个batch的最后一帧索引
        # last_skip = skip[skip_indices]  # B, C_skip, H_skip, W_skip
        # last_skip = last_skip.repeat_interleave(self.T_future, dim=0)  # B*T_future, C_skip, H_skip, W_skip

        # Y = self.dec(future_hid_flat, last_skip)  # B*20, C, H, W
        # Y = Y.reshape(B, self.T_future, C, H, W)  # B, 20, C, H, W
        # Y = Y.permute(0, 2, 1, 3, 4)  # B, C, 20, H, W
        Y=z
        return Y