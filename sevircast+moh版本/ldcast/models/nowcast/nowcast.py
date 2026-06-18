import collections
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from einops import rearrange, repeat
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau


class TemporalAttention(nn.Module):
    def __init__(
            self, channels, context_channels=None,
            head_dim=32, num_heads=8
    ):
        super().__init__()
        self.channels = channels
        if context_channels is None:
            context_channels = channels
        self.context_channels = context_channels
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.inner_dim = head_dim * num_heads
        self.attn_scale = self.head_dim ** -0.5

        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")

        self.KV = nn.Linear(context_channels, self.inner_dim * 2)
        self.Q = nn.Linear(channels, self.inner_dim)
        self.proj = nn.Linear(self.inner_dim, channels)

    def forward(self, x, y=None):
        if y is None:
            y = x

        (K, V) = self.KV(y).chunk(2, dim=-1)
        (B, Dk, H, W, C) = K.shape
        shape = (B, Dk, H, W, self.num_heads, self.head_dim)
        K = K.reshape(shape)
        V = V.reshape(shape)

        Q = self.Q(x)
        (B, Dq, H, W, C) = Q.shape
        shape = (B, Dq, H, W, self.num_heads, self.head_dim)
        Q = Q.reshape(shape)

        K = K.permute((0, 2, 3, 4, 5, 1))  # K^T
        V = V.permute((0, 2, 3, 4, 1, 5))
        Q = Q.permute((0, 2, 3, 4, 1, 5))

        attn = torch.matmul(Q, K) * self.attn_scale
        attn = F.softmax(attn, dim=-1)
        y = torch.matmul(attn, V)

        y = y.permute((0, 4, 1, 2, 3, 5))
        y = y.reshape((B, Dq, H, W, C))
        y = self.proj(y)

        return y


class MLP(nn.Sequential):
    def __init__(self, dim, dim_mul=4):
        inner_dim = dim * dim_mul
        sequence = [
            nn.Linear(dim, inner_dim),
            nn.SiLU(),
            nn.Linear(inner_dim, dim)
        ]
        super().__init__(*sequence)


class TemporalTransformer(nn.Module):
    def __init__(self,
                 channels,
                 mlp_dim_mul=1,
                 **kwargs
                 ):
        super().__init__()
        self.attn1 = TemporalAttention(channels, **kwargs)
        self.attn2 = TemporalAttention(channels, **kwargs)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)
        self.mlp = MLP(channels, dim_mul=mlp_dim_mul)

    def forward(self, x, y):
        x = self.attn1(self.norm1(x)) + x  # self attention
        x = self.attn2(self.norm2(x), y) + x  # cross attention
        return self.mlp(self.norm3(x)) + x  # feed-forward


def positional_encoding(position, dims, add_dims=()):
    div_term = torch.exp(
        torch.arange(0, dims, 2, device=position.device) *
        (-math.log(10000.0) / dims)
    )

    if position.ndim == 1:
        arg = position[:, None] * div_term[None, :]
    else:
        arg = position[:, :, None] * div_term[None, None, :]

    pos_enc = torch.concat(
        [torch.sin(arg), torch.cos(arg)],
        dim=-1
    )

    if add_dims:
        for dim in add_dims:
            pos_enc = pos_enc.unsqueeze(dim)

    return pos_enc


class HaarWaveletTransform(nn.Module):
    def __init__(self, levels=2):
        """Haar小波变换层，用于对特征进行多尺度分解"""
        super(HaarWaveletTransform, self).__init__()
        self.levels = levels

    def forward(self, x):
        """
        输入: (B, C, 1, H, W) - 单帧输入
        输出: 小波系数列表，按重建顺序组织
        """
        # 去除时间维度，处理单帧
        x = x.squeeze(2)  # (B, C, H, W)

        # 存储所有层级的系数
        all_coeffs = []
        approximation = x

        # 多级小波分解
        for level in range(self.levels):
            LL, LH, HL, HH = self._haar_decompose_2d(approximation)

            # 存储当前层级的所有系数
            all_coeffs.append((LL, LH, HL, HH))

            # 下一级分解使用当前LL
            approximation = LL

        # 按重建顺序组织系数：[最深层LL, 各层细节系数从深到浅]
        coeffs_list = []

        # 添加最深层的LL (approximation coefficient)
        coeffs_list.append(all_coeffs[-1][0])  # 最后一层的LL

        # 添加细节系数，从最深层到最浅层
        for level in reversed(range(self.levels)):
            LL, LH, HL, HH = all_coeffs[level]
            coeffs_list.extend([LH, HL, HH])

        return coeffs_list

    def _haar_decompose_2d(self, x):
        """
        对输入的2D特征进行一级Haar小波分解
        x: (B, C, H, W)
        返回: LL, LH, HL, HH
        """
        # 确保输入维度为偶数
        _, _, h, w = x.shape
        if h % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
        if w % 2 == 1:
            x = F.pad(x, (0, 1, 0, 0), mode='reflect')

        # 更新尺寸
        _, _, h, w = x.shape

        # 创建滤波器
        low_filter = torch.tensor([1, 1], dtype=torch.float32, device=x.device) / 2.0
        high_filter = torch.tensor([1, -1], dtype=torch.float32, device=x.device) / 2.0

        # 垂直方向变换（行）
        x_rows = rearrange(x, 'b c h w -> (b c h) w')
        x_rows = x_rows.view((x_rows.shape[0], w // 2, 2))
        L_rows = (x_rows[:, :, 0] * low_filter[0] + x_rows[:, :, 1] * low_filter[1])
        H_rows = (x_rows[:, :, 0] * high_filter[0] + x_rows[:, :, 1] * high_filter[1])

        L_rows = rearrange(L_rows, '(b c h) w -> b c h w', b=x.shape[0], c=x.shape[1], h=h)
        H_rows = rearrange(H_rows, '(b c h) w -> b c h w', b=x.shape[0], c=x.shape[1], h=h)

        # 水平方向变换（列）
        L_rows_cols = rearrange(L_rows, 'b c h w -> (b c w) h')
        H_rows_cols = rearrange(H_rows, 'b c h w -> (b c w) h')

        L_rows_cols = L_rows_cols.view((L_rows_cols.shape[0], h // 2, 2))
        H_rows_cols = H_rows_cols.view((H_rows_cols.shape[0], h // 2, 2))

        # 计算子带
        LL = (L_rows_cols[:, :, 0] * low_filter[0] + L_rows_cols[:, :, 1] * low_filter[1])
        LH = (L_rows_cols[:, :, 0] * high_filter[0] + L_rows_cols[:, :, 1] * high_filter[1])
        HL = (H_rows_cols[:, :, 0] * low_filter[0] + H_rows_cols[:, :, 1] * low_filter[1])
        HH = (H_rows_cols[:, :, 0] * high_filter[0] + H_rows_cols[:, :, 1] * high_filter[1])

        # 重新排列回原始批次形状
        LL = rearrange(LL, '(b c w) h -> b c h w', b=x.shape[0], c=x.shape[1], w=w // 2)
        LH = rearrange(LH, '(b c w) h -> b c h w', b=x.shape[0], c=x.shape[1], w=w // 2)
        HL = rearrange(HL, '(b c w) h -> b c h w', b=x.shape[0], c=x.shape[1], w=w // 2)
        HH = rearrange(HH, '(b c w) h -> b c h w', b=x.shape[0], c=x.shape[1], w=w // 2)

        return LL, LH, HL, HH


class InverseHaarWaveletTransform(nn.Module):
    def __init__(self, levels=2):
        """Haar逆小波变换层，用于重建特征"""
        super(InverseHaarWaveletTransform, self).__init__()
        self.levels = levels

    def forward(self, coeffs_list):
        """
        输入: 小波系数列表 [最深层LL, 最深层LH/HL/HH, ..., 最浅层LH/HL/HH]
        输出: (B, C, H, W)
        """
        # 获取最深层的LL系数作为起始
        approximation = coeffs_list[0]

        # 逐级重建，从最深层到最浅层
        coeff_idx = 1
        for level in range(self.levels):
            # 获取当前层级的细节系数
            LH = coeffs_list[coeff_idx]
            HL = coeffs_list[coeff_idx + 1]
            HH = coeffs_list[coeff_idx + 2]
            coeff_idx += 3

            # 重建当前层
            approximation = self._haar_reconstruct_2d(approximation, LH, HL, HH)

        return approximation

    def _haar_reconstruct_2d(self, LL, LH, HL, HH):
        """使用Haar小波进行二维逆变换重建"""
        batch_size, channels, h, w = LL.shape

        low_filter = torch.tensor([1, 1], dtype=torch.float32, device=LL.device) / 2.0
        high_filter = torch.tensor([1, -1], dtype=torch.float32, device=LL.device) / 2.0

        # 重排列以处理列
        LL_cols = rearrange(LL, 'b c h w -> (b c w) h')
        LH_cols = rearrange(LH, 'b c h w -> (b c w) h')
        HL_cols = rearrange(HL, 'b c h w -> (b c w) h')
        HH_cols = rearrange(HH, 'b c h w -> (b c w) h')

        cols_num = LL_cols.shape[0]

        # 重建行 (垂直方向)
        L_cols = torch.zeros((cols_num, h * 2), device=LL.device)
        H_cols = torch.zeros((cols_num, h * 2), device=LL.device)

        L_cols[:, 0::2] = LL_cols * low_filter[0] + LH_cols * high_filter[0]
        L_cols[:, 1::2] = LL_cols * low_filter[1] + LH_cols * high_filter[1]
        H_cols[:, 0::2] = HL_cols * low_filter[0] + HH_cols * high_filter[0]
        H_cols[:, 1::2] = HL_cols * low_filter[1] + HH_cols * high_filter[1]

        L_rows = rearrange(L_cols, '(b c w) h -> b c h w', b=batch_size, c=channels, w=w)
        H_rows = rearrange(H_cols, '(b c w) h -> b c h w', b=batch_size, c=channels, w=w)

        L_rows = rearrange(L_rows, 'b c h w -> (b c h) w')
        H_rows = rearrange(H_rows, 'b c h w -> (b c h) w')

        rows_num = L_rows.shape[0]

        # 重建完整图像 (水平方向)
        full = torch.zeros((rows_num, w * 2), device=LL.device)

        full[:, 0::2] = L_rows * low_filter[0] + H_rows * high_filter[0]
        full[:, 1::2] = L_rows * low_filter[1] + H_rows * high_filter[1]

        full = rearrange(full, '(b c h) w -> b c h w', b=batch_size, c=channels, h=h * 2)

        return full


class HaarWaveletTransformerPredictor(nn.Module):
    def __init__(
            self,
            autoencoder,
            embed_dim=32,
            train_autoenc=False,
            input_channels=32,
            hidden_dim=512,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=2048,
            future_frames=5,
            wave_levels=2
    ):
        """
        Haar小波变换和Transformer结合的预测模型
        数据流：4帧历史 → VAE压缩为1帧潜在表示 → 预测5帧潜在空间未来

        Args:
            autoencoder: VAE编码器 (4帧输入 → 1帧潜在表示)
            embed_dim: 潜在空间嵌入维度，应该设为32
            train_autoenc: 是否训练自编码器
            input_channels: VAE编码后的通道数（已弃用，使用embed_dim）
            hidden_dim: Transformer隐藏层维度
            nhead: 多头注意力头数
            future_frames: 预测的未来帧数
            wave_levels: 小波分解的层级数

        输出: (B, 32, 5, 32, 32) - 潜在空间5帧预测，不进行VAE解码
        """
        super(HaarWaveletTransformerPredictor, self).__init__()

        if not isinstance(autoencoder, collections.abc.Sequence):
            autoencoder = [autoencoder]
        num_inputs = len(autoencoder)
        if not isinstance(embed_dim, collections.abc.Sequence):
            embed_dim = [embed_dim] * num_inputs

        self.embed_dim = embed_dim

        self.autoencoder = nn.ModuleList()
        self.proj = nn.ModuleList()
        for i in range(num_inputs):
            ae = autoencoder[i].requires_grad_(train_autoenc)
            self.autoencoder.append(ae)
            proj = nn.Conv3d(ae.hidden_width, embed_dim[i], kernel_size=1)
            self.proj.append(proj)

        self.future_frames = future_frames
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        self.wave_levels = wave_levels

        # 小波变换层
        self.wavelet_transform = HaarWaveletTransform(levels=wave_levels)
        self.inverse_wavelet_transform = InverseHaarWaveletTransform(levels=wave_levels)

        # 计算小波分解后的特征数量 (1个LL + 3*(levels)个细节系数)
        self.num_coeffs = 1 + 3 * wave_levels

        # 特征投影层 - 将每个小波系数投影到隐藏维度
        # 使用embed_dim作为输入通道数，因为小波系数经过VAE编码和投影后通道数变为embed_dim
        proj_input_dim = embed_dim[0] if isinstance(embed_dim, list) else embed_dim
        self.feature_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(proj_input_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
            )
            for _ in range(self.num_coeffs)
        ])

        # 时间嵌入层 - 为每个未来时间步生成嵌入
        self.time_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        # TemporalTransformer层 - 每个小波系数一个
        self.transformers = nn.ModuleList([
            nn.ModuleList([
                TemporalTransformer(
                    channels=hidden_dim,
                    mlp_dim_mul=dim_feedforward // hidden_dim,
                    num_heads=nhead,
                    head_dim=hidden_dim // nhead
                )
                for _ in range(num_encoder_layers)
            ])
            for _ in range(self.num_coeffs)
        ])

        # 输出投影层 - 将隐藏维度投影回embed_dim通道数
        self.output_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, proj_input_dim, kernel_size=1)
            )
            for _ in range(self.num_coeffs)
        ])

        # 残差连接权重
        self.residual_weights = nn.ParameterList([
            nn.Parameter(torch.ones(1) * 0.1)
            for _ in range(self.num_coeffs)
        ])

    def forward(self, x):
        """
        输入: (B, C, 4, H, W) - 4帧历史输入
        经过VAE编码后: (B, embed_dim, 1, H_latent, W_latent) - 压缩为1帧潜在表示
        输出: (B, 32, 5, 32, 32) - 潜在空间5帧预测，不进行VAE解码
        """
        # VAE编码：(B, C, 4, H, W) → (B, embed_dim, 1, H_latent, W_latent)
        z = self.autoencoder[0].encode(x)[0]  # VAE压缩4帧为1帧潜在表示
        z = self.proj[0](z)  # 投影到embed_dim维度
        # print("zshape")
        # print(z.shape)
        batch_size, channels, _, height, width = z.shape

        # 小波变换 - 分解1帧潜在表示为多尺度系数
        wavelet_coeffs = self.wavelet_transform(z)  # List of (B, embed_dim, H_i, W_i)

        # 预测每个未来帧的小波系数
        future_frames_coeffs = []

        for t in range(self.future_frames):
            # 生成当前时间步的时间嵌入
            time_step = torch.tensor([t + 1], device=z.device, dtype=torch.float32)
            time_embed = positional_encoding(time_step, self.hidden_dim)  # (1, hidden_dim)
            time_embed = self.time_proj(time_embed)  # (1, hidden_dim)

            predicted_coeffs = []

            # 处理每个小波系数
            for coeff_idx, coeff in enumerate(wavelet_coeffs):
                # 投影到隐藏维度
                hidden_feat = self.feature_proj[coeff_idx](coeff)  # (B, hidden_dim, H, W)

                # 准备特征和时间查询
                H, W = hidden_feat.shape[2], hidden_feat.shape[3]

                # 将特征重塑为序列形式
                context_feat = rearrange(hidden_feat, 'b c h w -> b 1 h w c')  # (B, 1, H, W, hidden_dim)

                # 扩展时间嵌入为查询
                time_query = repeat(time_embed, '1 d -> b 1 h w d',
                                    b=batch_size, h=H, w=W)  # (B, 1, H, W, hidden_dim)

                # 通过Transformer层处理
                transformed_feat = time_query
                for transformer_layer in self.transformers[coeff_idx]:
                    transformed_feat = transformer_layer(transformed_feat, context_feat)

                # 重塑回2D特征图
                transformed_feat = rearrange(transformed_feat, 'b 1 h w c -> b c h w')

                # 添加残差连接
                predicted_feat = transformed_feat + self.residual_weights[coeff_idx] * hidden_feat

                # 投影回embed_dim通道数
                predicted_coeff = self.output_proj[coeff_idx](predicted_feat)

                # 添加跳跃连接以保持细节
                predicted_coeff = predicted_coeff + coeff

                predicted_coeffs.append(predicted_coeff)

            future_frames_coeffs.append(predicted_coeffs)

        # 重建每一帧
        reconstructed_frames = []

        for t in range(self.future_frames):
            # 逆小波变换重建当前帧
            reconstructed_frame = self.inverse_wavelet_transform(future_frames_coeffs[t])

            # 添加时间维度
            reconstructed_frame = reconstructed_frame.unsqueeze(2)  # (B, embed_dim, 1, H_latent, W_latent)
            reconstructed_frames.append(reconstructed_frame)

        # 连接所有预测帧
        predicted_sequence = torch.cat(reconstructed_frames, dim=2)  # (B, embed_dim, 5, H_latent, W_latent)
        # print("wavetranshou shape")
        # print(predicted_sequence.shape)
        # 直接返回潜在空间预测结果，不进行VAE解码
        # 输出: (B, 32, 5, 32, 32)

        return predicted_sequence