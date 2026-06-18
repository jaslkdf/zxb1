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
        输入: (B, C, T, H, W) - 多帧输入
        输出: 每帧的小波系数列表，按重建顺序组织
        """
        batch_size, channels, num_frames, height, width = x.shape

        # 存储所有帧的小波系数
        all_frames_coeffs = []

        # 对每一帧进行小波分解
        for t in range(num_frames):
            frame = x[:, :, t, :, :]  # (B, C, H, W)
            frame_coeffs = self._decompose_single_frame(frame)
            all_frames_coeffs.append(frame_coeffs)

        # 重新组织数据：按小波系数类型组织时间序列
        # all_frames_coeffs[t][coeff_idx] -> coeffs_time_series[coeff_idx][t]
        num_coeffs = len(all_frames_coeffs[0])
        coeffs_time_series = []

        for coeff_idx in range(num_coeffs):
            time_series = []
            for t in range(num_frames):
                time_series.append(all_frames_coeffs[t][coeff_idx])
            coeffs_time_series.append(time_series)

        return coeffs_time_series

    def _decompose_single_frame(self, x):
        """对单帧进行小波分解"""
        # 存储所有层级的系数
        all_coeffs = []
        approximation = x

        # 多级小波分解
        for level in range(self.levels):
            LL, LH, HL, HH = self._haar_decompose_2d(approximation)
            all_coeffs.append((LL, LH, HL, HH))
            approximation = LL

        # 按重建顺序组织系数：[最深层LL, 各层细节系数从深到浅]
        coeffs_list = []
        coeffs_list.append(all_coeffs[-1][0])  # 最后一层的LL

        # 添加细节系数，从最深层到最浅层
        for level in reversed(range(self.levels)):
            LL, LH, HL, HH = all_coeffs[level]
            coeffs_list.extend([LH, HL, HH])

        return coeffs_list

    def _haar_decompose_2d(self, x):
        """对输入的2D特征进行一级Haar小波分解"""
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

    def forward(self, coeffs_time_series):
        """
        输入: 小波系数时间序列列表
        输出: (B, C, T, H, W)
        """
        num_coeffs = len(coeffs_time_series)
        num_frames = len(coeffs_time_series[0])

        # 重建每一帧
        reconstructed_frames = []

        for t in range(num_frames):
            # 获取当前帧的所有小波系数
            frame_coeffs = []
            for coeff_idx in range(num_coeffs):
                frame_coeffs.append(coeffs_time_series[coeff_idx][t])

            # 重建当前帧
            reconstructed_frame = self._reconstruct_single_frame(frame_coeffs)
            reconstructed_frames.append(reconstructed_frame)

        # 堆叠所有帧
        reconstructed_sequence = torch.stack(reconstructed_frames, dim=2)  # (B, C, T, H, W)

        return reconstructed_sequence

    def _reconstruct_single_frame(self, coeffs_list):
        """重建单帧"""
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


class TimeStepEmbedding(nn.Module):
    def __init__(self, embed_dim, max_time_steps=100):
        """时间步嵌入层"""
        super().__init__()
        self.embed_dim = embed_dim
        self.max_time_steps = max_time_steps

        # 学习型时间嵌入
        self.time_embed = nn.Embedding(max_time_steps, embed_dim)

        # 位置编码风格的时间嵌入
        self.pos_embed_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, time_steps):
        """
        Args:
            time_steps: (B, T) 或 (T,) - 时间步索引
        Returns:
            time_embeds: (B, T, embed_dim) 或 (T, embed_dim)
        """
        if time_steps.dim() == 1:
            time_steps = time_steps.unsqueeze(0)  # (1, T)

        # 学习型嵌入
        learned_embed = self.time_embed(time_steps)  # (B, T, embed_dim)

        # 位置编码风格嵌入
        pos_embed = positional_encoding(time_steps.float(), self.embed_dim)  # (B, T, embed_dim)
        pos_embed = self.pos_embed_proj(pos_embed)

        # 结合两种嵌入
        combined_embed = learned_embed + pos_embed

        return combined_embed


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
            input_frames=4,
            future_frames=20,
            wave_levels=2,
            max_time_steps=100
    ):
        """
        Haar小波变换和Transformer结合的预测模型
        数据流：4帧历史 → VAE编码保持4帧 → 预测20帧潜在空间未来

        Args:
            autoencoder: VAE编码器 (4帧输入 → 4帧潜在表示)
            embed_dim: 潜在空间嵌入维度，应该设为32
            train_autoenc: 是否训练自编码器
            hidden_dim: Transformer隐藏层维度
            nhead: 多头注意力头数
            input_frames: 输入历史帧数 (4)
            future_frames: 预测的未来帧数 (20)
            wave_levels: 小波分解的层级数
            max_time_steps: 最大时间步数，用于时间嵌入

        输出: (B, 32, 20, 32, 32) - 潜在空间20帧预测，不进行VAE解码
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

        self.input_frames = input_frames
        self.future_frames = future_frames
        self.total_frames = input_frames + future_frames
        self.hidden_dim = hidden_dim
        self.wave_levels = wave_levels

        # 小波变换层
        self.wavelet_transform = HaarWaveletTransform(levels=wave_levels)
        self.inverse_wavelet_transform = InverseHaarWaveletTransform(levels=wave_levels)

        # 计算小波分解后的特征数量 (1个LL + 3*(levels)个细节系数)
        self.num_coeffs = 1 + 3 * wave_levels

        # 时间步嵌入
        proj_input_dim = embed_dim[0] if isinstance(embed_dim, list) else embed_dim
        self.time_embedding = TimeStepEmbedding(hidden_dim, max_time_steps)

        # 特征投影层 - 将每个小波系数投影到隐藏维度
        self.feature_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(proj_input_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
            )
            for _ in range(self.num_coeffs)
        ])

        # 时间融合层 - 将时间嵌入融合到空间特征中
        self.time_fusion = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU()
            )
            for _ in range(self.num_coeffs)
        ])

        # Transformer编码器 - 处理输入序列
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        # Transformer解码器 - 生成未来序列
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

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
        经过VAE编码后: (B, embed_dim, 4, H_latent, W_latent) - 保持4帧潜在表示
        输出: (B, 32, 20, 32, 32) - 潜在空间20帧预测，不进行VAE解码
        """
        # VAE编码：(B, C, 4, H, W) → (B, embed_dim, 4, H_latent, W_latent)
        z = self.autoencoder[0].encode(x)[0]  # VAE编码保持4帧
        z = self.proj[0](z)  # 投影到embed_dim维度

        batch_size, channels, input_frames, height, width = z.shape

        # 小波变换 - 分解每一帧为多尺度系数
        # 输出: coeffs_time_series[coeff_idx][t] -> (B, embed_dim, H_i, W_i)
        coeffs_time_series = self.wavelet_transform(z)

        # 为输入和输出序列生成时间步
        input_time_steps = torch.arange(self.input_frames, device=z.device)  # [0, 1, 2, 3]
        future_time_steps = torch.arange(
            self.input_frames, self.input_frames + self.future_frames, device=z.device
        )  # [4, 5, ..., 23]

        # 生成时间嵌入
        input_time_embeds = self.time_embedding(input_time_steps)  # (1, 4, hidden_dim)
        future_time_embeds = self.time_embedding(future_time_steps)  # (1, 20, hidden_dim)

        # 处理每种小波系数
        predicted_coeffs_time_series = []

        for coeff_idx in range(self.num_coeffs):
            # 获取当前小波系数的时间序列
            coeff_sequence = coeffs_time_series[coeff_idx]  # List of (B, embed_dim, H_i, W_i)

            # 投影到隐藏维度并添加时间信息
            encoded_sequence = []
            H, W = coeff_sequence[0].shape[2], coeff_sequence[0].shape[3]

            for t, coeff in enumerate(coeff_sequence):
                # 空间特征投影
                spatial_feat = self.feature_proj[coeff_idx](coeff)  # (B, hidden_dim, H, W)

                # 时间嵌入扩展到空间维度
                time_embed = input_time_embeds[0, t:t + 1, :]  # (1, hidden_dim)
                time_embed = repeat(time_embed, '1 d -> b d h w',
                                    b=batch_size, h=H, w=W)  # (B, hidden_dim, H, W)

                # 融合时间和空间信息
                combined_feat = torch.cat([spatial_feat, time_embed], dim=1)  # (B, 2*hidden_dim, H, W)
                fused_feat = self.time_fusion[coeff_idx](combined_feat)  # (B, hidden_dim, H, W)

                # 重塑为序列格式用于Transformer
                seq_feat = rearrange(fused_feat, 'b d h w -> b (h w) d')  # (B, H*W, hidden_dim)
                encoded_sequence.append(seq_feat)

            # 堆叠输入序列
            input_sequence = torch.stack(encoded_sequence, dim=1)  # (B, 4, H*W, hidden_dim)
            input_sequence = rearrange(input_sequence, 'b t hw d -> b (t hw) d')  # (B, 4*H*W, hidden_dim)

            # Transformer编码
            encoded_features = self.transformer_encoder(input_sequence)  # (B, 4*H*W, hidden_dim)

            # 准备解码器查询（未来时间步）
            future_queries = []
            for t in range(self.future_frames):
                time_embed = future_time_embeds[0, t:t + 1, :]  # (1, hidden_dim)
                time_embed = repeat(time_embed, '1 d -> b hw d',
                                    b=batch_size, hw=H * W)  # (B, H*W, hidden_dim)
                future_queries.append(time_embed)

            future_query_sequence = torch.stack(future_queries, dim=1)  # (B, 20, H*W, hidden_dim)
            future_query_sequence = rearrange(future_query_sequence,
                                              'b t hw d -> b (t hw) d')  # (B, 20*H*W, hidden_dim)

            # Transformer解码
            decoded_features = self.transformer_decoder(
                future_query_sequence, encoded_features
            )  # (B, 20*H*W, hidden_dim)

            # 重塑回空间格式并投影
            decoded_features = rearrange(decoded_features, 'b (t hw) d -> b t (hw) d',
                                         t=self.future_frames, hw=H * W)  # (B, 20, H*W, hidden_dim)

            predicted_coeffs = []
            for t in range(self.future_frames):
                # 重塑为2D特征图
                feat_2d = rearrange(decoded_features[:, t], 'b (h w) d -> b d h w', h=H, w=W)

                # 输出投影
                predicted_coeff = self.output_proj[coeff_idx](feat_2d)  # (B, embed_dim, H, W)

                # 如果是LL系数，添加残差连接
                if coeff_idx == 0 and t < self.input_frames:
                    # 对于前几帧，可以使用输入作为残差
                    reference_coeff = coeff_sequence[min(t, len(coeff_sequence) - 1)]
                    predicted_coeff = predicted_coeff + self.residual_weights[coeff_idx] * reference_coeff

                predicted_coeffs.append(predicted_coeff)

            predicted_coeffs_time_series.append(predicted_coeffs)

        # 逆小波变换重建预测序列
        reconstructed_sequence = self.inverse_wavelet_transform(predicted_coeffs_time_series)

        # 输出: (B, embed_dim, 20, H_latent, W_latent)
        return reconstructed_sequence