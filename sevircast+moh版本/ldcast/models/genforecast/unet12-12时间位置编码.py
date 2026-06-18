import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

import einops


class TimePositionalEncoding(nn.Module):
    """时间位置编码模块，为时间序列添加位置信息"""
    def __init__(self, d_model, max_len=100, temperature=10000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.temperature = temperature
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算除数项
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(temperature) / d_model))
        
        # 应用正弦和余弦函数
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为buffer，不参与梯度更新但会随模型移动设备
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        参数:
        x: 形状为 (B, T, S, D) 的输入张量
        
        返回:
        添加了时间位置编码的张量，形状保持不变
        """
        B, T, S, D = x.shape
        
        # 获取对应长度的位置编码 [T, D]
        pos_encoding = self.pe[:T, :].unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
        
        # 广播到匹配输入张量的形状 [B, T, S, D]
        pos_encoding = pos_encoding.expand(B, T, S, D)
        
        return x + pos_encoding


class LearnableTimePositionalEncoding(nn.Module):
    """可学习的时间位置编码"""
    def __init__(self, d_model, max_len=100):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        
        # 可学习的位置嵌入
        self.time_embedding = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        
    def forward(self, x):
        """
        参数:
        x: 形状为 (B, T, S, D) 的输入张量
        """
        B, T, S, D = x.shape
        
        # 获取时间位置编码 [T, D]
        time_pos = self.time_embedding[:T, :].unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
        
        # 广播并添加到输入
        time_pos = time_pos.expand(B, T, S, D)
        
        return x + time_pos


class TemporalAttention(nn.Module):
    """时间维度的自注意力机制，在时间维度上计算注意力"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        
        # 时间维度注意力的QKV投影
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # 输入x的形状: [B, T, S, D]
        # B=批量大小, T=时间帧数, S=空间维度, D=特征维度
        b, t, s, d = x.shape
        
        # 将x变成 [B*S, T, D] 以便在时间维度上进行注意力计算
        x = rearrange(x, 'b t s d -> (b s) t d')
        
        # 投影为查询、键、值
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        # 注意力计算
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        # 聚合值向量
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
        # 恢复形状为 [B, T, S, D]
        out = rearrange(out, '(b s) t d -> b t s d', b=b, s=s)
        
        return out


class SpatialAttention(nn.Module):
    """空间维度的自注意力机制，在空间维度上计算注意力"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        
        # 空间维度注意力的QKV投影
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # 输入x的形状: [B, T, S, D]
        # B=批量大小, T=时间帧数, S=空间维度, D=特征维度
        b, t, s, d = x.shape
        
        # 将x变成 [B*T, S, D] 以便在空间维度上进行注意力计算
        x = rearrange(x, 'b t s d -> (b t) s d')
        
        # 投影为查询、键、值
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        # 注意力计算
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        # 聚合值向量
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
        # 恢复形状为 [B, T, S, D]
        out = rearrange(out, '(b t) s d -> b t s d', b=b, t=t)
        
        return out


class MemoryEfficientFeedForward(nn.Module):
    """内存优化版本的前馈网络"""
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        hidden_dim = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
    
    def forward(self, x):
        return self.net(x)


def modulate(x, shift, scale):
    """AdaLN调制函数"""
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size  # 记录输出维度

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ST_DiTBlock(nn.Module):
    """
    修改版本的时空扩散变换器块，适用于(B,T,S,D)输入格式，带有AdaLN时间条件
    """
    def __init__(self, dim, num_heads, dim_head=64, mlp_ratio=4.0):
        super().__init__()
        # 记录块的维度
        self.dim = dim  # 使用传入的维度参数
        # 自注意力层和归一化 - 归一化最后一个维度
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)  # 使用dim参数
        # 使用时空联合注意力
        self.attn1 = TemporalAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim_head,
            dropout=0.0,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)  # 使用dim参数
        self.attn2 = SpatialAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim_head,
            dropout=0.0,
        )
        # 前馈网络层和归一化
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)  # 使用dim参数
        self.ff = MemoryEfficientFeedForward(dim, mlp_ratio)
        # 添加AdaLN调制
        # 9个参数: 时间注意力的偏移、缩放、门控 + 空间注意力的偏移、缩放、门控 + MLP的偏移、缩放、门控
        self.adaLN_modulation = nn.Linear(dim, 9 * dim)  # 使用dim参数确定输出维度
        
    def forward(self, x, t_emb):
        """
        前向传播，包含内存优化和时间条件
        参数:
        x: (B, T, S, D) 形状的输入特征，其中D=640
        t_emb: (B, D) 形状的时间嵌入，其中D=640
        返回:
        (B, T, S, D) 形状的输出特征
        """
        # 从时间嵌入生成调制参数
        shift_time, scale_time, gate_time, shift_space, scale_space, gate_space, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(9, dim=1)
        
        # 为新的输入形状调整门控参数的维度
        # 从 [B, D] 扩展到 [B, 1, 1, D]
        gate_time = gate_time.unsqueeze(1).unsqueeze(1)
        gate_mlp = gate_mlp.unsqueeze(1).unsqueeze(1)
        shift_time = shift_time.unsqueeze(1).unsqueeze(1)
        scale_time = scale_time.unsqueeze(1).unsqueeze(1)
        shift_mlp = shift_mlp.unsqueeze(1).unsqueeze(1)
        scale_mlp = scale_mlp.unsqueeze(1).unsqueeze(1)
        shift_space = shift_space.unsqueeze(1).unsqueeze(1)
        scale_space = scale_space.unsqueeze(1).unsqueeze(1)
        gate_space = gate_space.unsqueeze(1).unsqueeze(1)
        
        # 时间注意力分支
        normed_x1 = self.norm1(x)
        modulated_x1 = normed_x1 * (1 + scale_time) + shift_time
        attn_out1 = self.attn1(modulated_x1)
        x = x + gate_time * attn_out1
        
        # 空间注意力分支
        normed_x2 = self.norm2(x)
        modulated_x2 = normed_x2 * (1 + scale_space) + shift_space
        attn_out2 = self.attn2(modulated_x2)
        x = x + gate_space * attn_out2

        # 前馈网络分支
        normed_x3 = self.norm3(x)
        modulated_x3 = normed_x3 * (1 + scale_mlp) + shift_mlp
        ff_out = self.ff(modulated_x3)
        x = x + gate_mlp * ff_out
        
        return x


class BTSDToBCTHWConverter(nn.Module):
    """
    将(B,T,S,D)格式转换为(B,C,T,H,W)格式
    
    参数:
    - t_patch_size: 时间维度的patch大小
    - spatial_patch_size: 空间维度的patch大小
    """
    def __init__(self, patch_t, patch_size):
        super().__init__()
        self.patch_t = patch_t
        self.patch_size = patch_size
        self.xbacklinear = nn.Linear(160, 32)
        
    def forward(self, x, h, w):
        """
        参数:
        - x: 形状为(B,T,S,D)的输入张量
        - h: 空间高度token数量，满足S=h*w
        - w: 空间宽度token数量
        
        返回:
        - 形状为(B,C,T,H,W)的输出张量，其中:
          C = D // (t_patch_size * spatial_patch_size * spatial_patch_size)
          T = T * t_patch_size
          H = h * spatial_patch_size
          W = w * spatial_patch_size
        """
        B, T, S, D = x.shape
        assert S == h * w, f"空间维度不匹配: S={S}, h*w={h*w}"
        
        # 计算通道数
        patch_dim = self.patch_t * self.patch_size * self.patch_size
        C = D // patch_dim
        
        # 使用einops重排张量
        # 从 [B, T, h*w, pt*ph*pw*C] 到 [B, C, T*pt, h*ph, w*pw]
        x = rearrange(
            x, 
            'b t (h w) (pt ph pw c) -> b c (t pt) (h ph) (w pw)', 
            h=h, w=w, 
            pt=self.patch_t, 
            ph=self.patch_size, 
            pw=self.patch_size, 
            c=C
        )
        x = x.permute(0, 2, 3, 4, 1)
        x = self.xbacklinear(x)
        x = x.permute(0, 4, 1, 2, 3)
        return x


class FinalLayer(nn.Module):
    """
    The final layer of IPT.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
    def forward(self, x, c):
        # 获取原始形状
        B, T, S, D = x.shape
        
        # 重塑以便应用LayerNorm：(B, T, S, D) -> (B*T*S, D)
        x_reshaped = x.reshape(-1, D)
        
        # 应用LayerNorm
        x_norm = self.norm_final(x_reshaped)
        
        # 恢复原始形状：(B*T*S, D) -> (B, T, S, D)
        x_norm = x_norm.reshape(B, T, S, D)
        
        # 从adaLN_modulation获取shift和scale
        shift_scale = self.adaLN_modulation(c)  # 形状：[B, 2*D]
        shift, scale = shift_scale.chunk(2, dim=1)  # 各自形状：[B, D]
        
        # 重塑shift和scale以正确广播
        # 从[B, D]到[B, 1, 1, D]以匹配[B, T, S, D]
        shift = shift.unsqueeze(1).unsqueeze(1)
        scale = scale.unsqueeze(1).unsqueeze(1)
        
        # 使用正确的广播应用调制
        x = x_norm * (1 + scale) + shift
        
        return x


class InputEmbedder(nn.Module):
    def __init__(self, in_channels, hidden_size, bias=True):
        super(InputEmbedder, self).__init__()
        # 检测到输入通道不匹配
        if in_channels != 32:  
            self.channel_adapter = nn.Conv3d(32, in_channels, kernel_size=1, stride=1, padding=0)
            self.needs_adaptation = True
        else:
            self.needs_adaptation = False
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=3, stride=1, padding=1, bias=bias)
        
    def forward(self, x):
        # 如果需要，先调整通道数
        if self.needs_adaptation:
            x = self.channel_adapter(x)
        return self.proj(x)


class Downsample3D(nn.Module):
    """
    原始的3D下采样模块，对空间维度进行下采样，同时保持时间维度不变
    """
    def __init__(self, n_feat):
        super(Downsample3D, self).__init__()
        self.body = nn.Sequential(
            nn.Conv3d(n_feat, n_feat * 2, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
        )
    
    def forward(self, x):
        return self.body(x)


class Upsample3D(nn.Module):
    """
    原始的3D上采样模块，对空间维度进行上采样，同时保持时间维度不变
    """
    def __init__(self, n_feat):
        super(Upsample3D, self).__init__()
        self.body = nn.Sequential(
            nn.Conv3d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Upsample(scale_factor=(1, 2, 2), mode='nearest')
        )
    
    def forward(self, x):
        return self.body(x)


class DimensionConverter(nn.Module):
    """
    维度转换器：在(B,T,S,D)和(B,C,T,H,W)格式之间进行转换
    """
    def __init__(self, patch_t, patch_size):
        super(DimensionConverter, self).__init__()
        self.t = patch_t
        self.patch_size = patch_size
        
    def to_bcthw(self, x, h, w):
        """
        从(B,T,S,D)转换为(B,C,T,H,W)
        参数:
            x: 形状为(B,T,S,D)的张量
            h, w: 空间维度的高度和宽度
        """
        # 获取批次大小和其他维度
        b, t, s, d = x.shape
        
        # 确定通道数C
        patch_dim = self.t * self.patch_size * self.patch_size
        c = d // patch_dim
        
        # 重排张量
        x = rearrange(
            x, 
            'b t (h w) (pt ph pw c) -> b c (t pt) (h ph) (w pw)', 
            h=h, w=w, pt=self.t, ph=self.patch_size, pw=self.patch_size, c=c
        )
        
        return x
    
    def to_btsd(self, x):
        """
        从(B,C,T,H,W)转换为(B,T,S,D)
        """
        # 使用Rearrange层实现转换
        x = rearrange(
            x, 
            'b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', 
            pt=self.t, ph=self.patch_size, pw=self.patch_size
        )
        
        return x


class DownsampleWithDimConversion(nn.Module):
    """
    结合维度转换的下采样模块
    """
    def __init__(self, dim, patch_t, patch_size):
        super(DownsampleWithDimConversion, self).__init__()
        self.converter = DimensionConverter(patch_t, patch_size)
        
        # 确定通道数
        patch_dim = patch_t * patch_size * patch_size
        n_feat = dim // patch_dim
        
        # 3D下采样模块
        self.downsample = Downsample3D(n_feat)
    
    def forward(self, x, h, w):
        """
        参数:
            x: 形状为(B,T,S,D)的张量
            h, w: 空间维度的高度和宽度
        """
        # 转换到(B,C,T,H,W)
        x_bcthw = self.converter.to_bcthw(x, h, w)
        
        # 执行下采样
        x_downsampled = self.downsample(x_bcthw)
        
        # 转换回(B,T,S,D)
        x_btsd = self.converter.to_btsd(x_downsampled)
        
        return x_btsd, h//2, w//2  # 返回新的h和w


class UpsampleWithDimConversion(nn.Module):
    """
    结合维度转换的上采样模块
    """
    def __init__(self, dim, patch_t, patch_size):
        super(UpsampleWithDimConversion, self).__init__()
        self.converter = DimensionConverter(patch_t, patch_size)
        
        # 确定通道数
        patch_dim = patch_t * patch_size * patch_size
        n_feat = dim // patch_dim
        
        # 3D上采样模块
        self.upsample = Upsample3D(n_feat)
    
    def forward(self, x, h, w):
        """
        参数:
            x: 形状为(B,T,S,D)的张量
            h, w: 空间维度的高度和宽度
        """
        # 转换到(B,C,T,H,W)
        x_bcthw = self.converter.to_bcthw(x, h, w)
        
        # 执行上采样
        x_upsampled = self.upsample(x_bcthw)
        
        # 转换回(B,T,S,D)
        x_btsd = self.converter.to_btsd(x_upsampled)
        
        return x_btsd, h*2, w*2  # 返回新的h和w


class ST_DiT(nn.Module):
    """
    内存优化版本的时空扩散变换器，专注于UNet结构优化，添加了时间位置编码
    """
    def __init__(
        self,
        input_sizeh=32,      # 空间分辨率
        input_sizew=32,
        time_length=5,      # 时间步长
        in_channels=32,     # 输入通道数
        hidden_size=640,    # 基础隐藏维度
        patch_t=1,
        patch_size=2,
        num_frames=5,
        emb_dropout=0.,
        depth=[2, 3, 4, 3, 2],  # 各层的Transformer块数量
        num_heads=8,        # 注意力头数
        mlp_ratio=4.0,      # 前馈网络扩展比率
        learn_sigma=False,  # 默认不预测方差
        posemb_type='rope2d',  # 位置编码类型
        attn_type='v2',     # 注意力类型
        out_channels=None,  # 输出通道数(可选)
        context_channels=None,  # 条件通道数(可选)
        time_pos_encoding='sinusoidal',  # 时间位置编码类型: 'sinusoidal' 或 'learnable'
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        
        # 灵活设置输出通道数
        if out_channels is not None:
            self.out_channels = out_channels
        else:
            self.out_channels = in_channels * 2 if learn_sigma else in_channels
            
        self.num_heads = num_heads
        self.time_length = time_length
        self.input_sizeh = input_sizeh
        self.input_sizew = input_sizew
        self.hidden_size = hidden_size
        self.final_proj = nn.Conv3d(160, 32, kernel_size=1, stride=1, padding=0)
        self.patch_t = patch_t
        self.patch_size = patch_size
        
        # 输入嵌入
        patch_dim = in_channels * patch_size ** 2
        self.x_embedder = nn.Sequential(
            Rearrange('b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', pt=self.patch_t, ph=self.patch_size, pw=self.patch_size),
            nn.Linear(128, 640)
        )
        
        # 时间位置编码
        if time_pos_encoding == 'sinusoidal':
            self.time_pos_encoding = TimePositionalEncoding(hidden_size, max_len=100)
            print("使用正弦余弦时间位置编码")
        elif time_pos_encoding == 'learnable':
            self.time_pos_encoding = LearnableTimePositionalEncoding(hidden_size, max_len=100)
            print("使用可学习时间位置编码")
        else:
            self.time_pos_encoding = None
            print("未使用时间位置编码")
        
        # 空间位置编码（可选）
        self.spatial_pos_encoding = nn.Linear(hidden_size, hidden_size)  # 动态编码
        self.dropout = nn.Dropout(emb_dropout)
        
        # 时间步嵌入
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # 条件处理
        if context_channels is not None:
            self.context_processor = nn.Sequential(
                nn.Linear(context_channels, hidden_size // 2),
                nn.SiLU(),
                nn.Linear(hidden_size // 2, hidden_size)
            )
        else:
            self.context_processor = None

        # 为不同层级创建投影层
        self.t_emb_proj_level2 = nn.Linear(hidden_size, hidden_size * 2)
        self.t_emb_proj_level3 = nn.Linear(hidden_size, hidden_size * 4)
        
        # Encoder - level 1
        self.encoder_level_1 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth[0])
        ])
        
        # 下采样层
        self.down1_2 = DownsampleWithDimConversion(hidden_size, patch_t, patch_size)

        # Encoder - level 2
        self.encoder_level_2 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 2, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth[1])
        ])
        
        # 下采样层
        self.down2_3 = DownsampleWithDimConversion(hidden_size * 2, patch_t, patch_size)
        
        # Latent space
        self.latent = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 4, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth[2])
        ])

        # Decoder - level 2
        self.up3_2 = UpsampleWithDimConversion(hidden_size*4, patch_t, patch_size)
        self.reduce_chan_level2 = nn.Conv3d(hidden_size * 6, hidden_size * 2, kernel_size=1, bias=True)
        self.decoder_level_2 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 2, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth[3])
        ])

        # Decoder - level 1
        self.up2_1 = UpsampleWithDimConversion(hidden_size*2, patch_t, patch_size)
        self.reduce_chan_level1 = nn.Conv3d(hidden_size * 3, hidden_size, kernel_size=1, bias=True)
        self.decoder_level_1 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth[4])
        ])

        # 输出层
        self.return_bcthw = BTSDToBCTHWConverter(patch_t, patch_size)
        self.final_layer = FinalLayer(hidden_size)
        
        # 初始化权重
        self.initialize_weights()
        
        # 显示模型配置
        print(f"ST_DiT配置: 输入={input_sizeh}x{input_sizew}x{time_length}, 通道={in_channels}->{self.out_channels}")
        print(f"隐藏维度={hidden_size}, 头数={num_heads}, 层深度={depth}")
        print(f"时间位置编码类型: {time_pos_encoding}")
        
        # 估计内存使用
        n_params = sum(p.numel() for p in self.parameters())
        print(f"参数量: {n_params/1e6:.2f}M")

    def initialize_weights(self):
        """初始化模型权重，简化版本"""
        # 基础初始化 - 所有线性层和卷积层使用xavier均匀初始化
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 时间嵌入器的特殊初始化
        if hasattr(self.t_embedder, 'mlp') and isinstance(self.t_embedder.mlp, nn.Sequential):
            for i in [0, 2]:  # 通常第一个和第三个是线性层
                if i < len(self.t_embedder.mlp) and isinstance(self.t_embedder.mlp[i], nn.Linear):
                    nn.init.normal_(self.t_embedder.mlp[i].weight, std=0.02)
        
        # 时间嵌入投影层的特殊初始化
        for layer_name in ['t_emb_proj_level2', 't_emb_proj_level3']:
            if hasattr(self, layer_name):
                layer = getattr(self, layer_name)
                if hasattr(layer, 'weight'):
                    nn.init.normal_(layer.weight, std=0.02)
                    if hasattr(layer, 'bias') and layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        
        # 输出层初始化为零，这是扩散模型中常见的做法
        if hasattr(self.final_layer, 'out_proj'):
            if hasattr(self.final_layer.out_proj, 'weight'):
                nn.init.zeros_(self.final_layer.out_proj.weight)
            if hasattr(self.final_layer.out_proj, 'bias') and self.final_layer.out_proj.bias is not None:
                nn.init.zeros_(self.final_layer.out_proj.bias)
                
        # 打印模型信息
        n_params = sum(p.numel() for p in self.parameters())
        print(f"模型初始化完成，参数量: {n_params/1e6:.2f}M")

    def _apply_blocks(self, x, blocks, t_emb=None):
        """
        应用一系列块到输入特征，支持时间嵌入条件和梯度检查点
        """
        out = x
        for block in blocks:
            out = block(out, t_emb)
        return out
        
    def forward(self, x, t, context=None):
        """
        ST_DiT的前向传播
        
        参数:
        x: (B, C, T, H, W) 形状的时空输入张量(噪声雷达回波序列)
        t: (B,) 形状的扩散时间步张量
        context: 可选的条件信息(可以是张量或字典)
        
        返回:
        (B, out_C, T, H, W) 形状的预测
        """
        # 处理条件信息
        first_key = list(context.keys())[0]
        cond = context[first_key]
        
        # 将条件和输入数据在时间维度上拼接
        x = torch.cat([cond, x], dim=2)
        
        # 嵌入输入 - 转换为(B,T,S,D)格式
        x = self.x_embedder(x)
        
        # 添加时间位置编码
        if self.time_pos_encoding is not None:
            x = self.time_pos_encoding(x)
            
        # 添加dropout
        x = self.dropout(x)
        
        # 处理扩散时间步嵌入
        t_emb = self.t_embedder(t)
        
        # 为不同层级创建时间嵌入
        t_emb_level1 = t_emb
        t_emb_level2 = self.t_emb_proj_level2(t_emb)
        t_emb_level3 = self.t_emb_proj_level3(t_emb)
        
        # Encoder - Level 1
        out_enc_level1 = self._apply_blocks(x, self.encoder_level_1, t_emb_level1)
        
        # 下采样到 Level 2
        inp_enc_level2, dh, dw = self.down1_2(out_enc_level1, self.input_sizeh//self.patch_size, self.input_sizew//self.patch_size)
        
        # Encoder - Level 2
        out_enc_level2 = self._apply_blocks(inp_enc_level2, self.encoder_level_2, t_emb_level2)
        
        # 下采样到 Level 3 (latent)
        inp_enc_level3, dh2, dw2 = self.down2_3(out_enc_level2, dh*2//self.patch_size, dw*2//self.patch_size)
        
        # Latent processing
        latent = self._apply_blocks(inp_enc_level3, self.latent, t_emb_level3)
        
        # Decoder - Level 2
        inp_dec_level2, dh1, dw1 = self.up3_2(latent, dh2, dw2)
        inp_dec_level2 = inp_dec_level2 + out_enc_level2
        
        # 处理解码器Level 2
        out_dec_level2 = self._apply_blocks(inp_dec_level2, self.decoder_level_2, t_emb_level2)
        
        # Decoder - Level 1
        inp_dec_level1, dh0, dw0 = self.up2_1(out_dec_level2, dh1, dw1)
        inp_dec_level1 = inp_dec_level1 + out_enc_level1
        
        # 处理解码器Level 1
        out_dec_level1 = self._apply_blocks(inp_dec_level1, self.decoder_level_1, t_emb_level1)
        
        # 最终输出 
        out_dec_level1 = self.final_layer(out_dec_level1, t_emb_level1)
        
        # 转换回(B,C,T,H,W)格式
        out_dec_level1 = self.return_bcthw(out_dec_level1, self.input_sizeh//2, self.input_sizew//2)
        
        # 提取预测的时间步
        x = out_dec_level1[:, :, 12:, :, :]
        return x