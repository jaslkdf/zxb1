import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

import einops


# class TemporalMoHAttention(nn.Module):
#     """基于MoE的时间维度注意力"""
#     def __init__(self, dim, num_heads=8, shared_head=2, routed_head=6, **moh_kwargs):
#         super().__init__()
#         self.moh_attn = MoHAttention(
#             dim=dim,
#             num_heads=num_heads,
#             shared_head=shared_head,
#             routed_head=routed_head,
#             **moh_kwargs  # 其他参数（如qkv_bias、attn_drop等）
#         )

#     def forward(self, x):
#         # 输入形状: [B, T, S, D]
#         B, T, S, D = x.shape
        
#         # 合并B和S -> [B*S, T, D]
#         x_transformed = rearrange(x, "b t s d -> (b s) t d")
        
#         # 应用MoHAttention（时间维度注意力）
#         x_out = self.moh_attn(x_transformed)  # 输出形状: [B*S, T, D]
        
#         # 恢复形状 -> [B, T, S, D]
#         x_out = rearrange(x_out, "(b s) t d -> b t s d", b=B, s=S)
#         return x_out


# class SpatialMoHAttention(nn.Module):
#     """基于MoE的空间维度注意力"""
#     def __init__(self, dim, num_heads=8, shared_head=2, routed_head=6, **moh_kwargs):
#         super().__init__()
#         self.moh_attn = MoHAttention(
#             dim=dim,
#             num_heads=num_heads,
#             shared_head=shared_head,
#             routed_head=routed_head,
#             **moh_kwargs  # 其他参数（如qkv_bias、attn_drop等）
#         )

#     def forward(self, x):
#         # 输入形状: [B, T, S, D]
#         B, T, S, D = x.shape
        
#         # 合并B和T -> [B*T, S, D]
#         x_transformed = rearrange(x, "b t s d -> (b t) s d")
        
#         # 应用MoHAttention（空间维度注意力）
#         x_out = self.moh_attn(x_transformed)  # 输出形状: [B*T, S, D]
        
#         # 恢复形状 -> [B, T, S, D]
#         x_out = rearrange(x_out, "(b t) s d -> b t s d", b=B, t=T)
#         return x_out

# class RadarMoHModel(nn.Module):
#     def __init__(self, in_channels=3, dim=512, time_heads=8, space_heads=8, 
#                  t_shared=2, t_routed=6, s_shared=2, s_routed=6):
#         super().__init__()
#         # 通道投影（C -> D）
#         self.channel_proj = nn.Linear(in_channels, dim)
        
#         # 时间注意力（MoH）
#         self.time_attn = TemporalMoHAttention(
#             dim=dim,
#             num_heads=time_heads,
#             shared_head=t_shared,
#             routed_head=t_routed,
#             attn_drop=0.1,
#             proj_drop=0.1
#         )
        
#         # 空间注意力（MoH）
#         self.space_attn = SpatialMoHAttention(
#             dim=dim,
#             num_heads=space_heads,
#             shared_head=s_shared,
#             routed_head=s_routed,
#             attn_drop=0.1,
#             proj_drop=0.1
#         )

#     def forward(self, x):
#         # 输入形状: [B, C, T, H, W]
#         B, C, T, H, W = x.shape
        
#         # 转换为 [B, T, S=H*W, D]
#         x = rearrange(x, "b c t h w -> b t (h w) c")
#         x = self.channel_proj(x)  # [B, T, S, D]
        
#         # 时间注意力
#         x = self.time_attn(x)      # 输出形状: [B, T, S, D]
        
#         # 空间注意力
#         x = self.space_attn(x)     # 输出形状: [B, T, S, D]
        
#         # 恢复原始空间维度（可选）
#         x = rearrange(x, "b t (h w) d -> b t h w d", h=H, w=W)
#         return x  # 输出形状: [B, T, H, W, D]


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



# class SpatioTemporalModule(nn.Module):
#     """组合时间和空间注意力的模块"""
#     def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
#         super().__init__()
#         self.temporal_attn = TemporalAttention(dim, heads, dim_head, dropout)
#         self.spatial_attn = SpatialAttention(dim, heads, dim_head, dropout)
        
#     def forward(self, x):
#         # 先进行时间维度的注意力
#         x = self.temporal_attn(x)
#         # 再进行空间维度的注意力
#         x = self.spatial_attn(x)
#         return x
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


# def modulate(x, shift, scale):
#     return x * (1 + scale.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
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
        # 6个参数: MSA的偏移、缩放、门控 + MLP的偏移、缩放、门控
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
        # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(6, dim=1)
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
        
        normed_x1 = self.norm1(x)
        
        modulated_x1 = normed_x1 * (1 + scale_time) + shift_time
    
        attn_out1 = self.attn1(modulated_x1)
        
        x = x + gate_time * attn_out1
        # spatial
        normed_x2 = self.norm2(x)

        modulated_x2 = normed_x2 * (1 + scale_space) + shift_space
        
        attn_out2 = self.attn2(modulated_x2)

        x = x + gate_space * attn_out2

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
        self.xbacklinear=nn.Linear(160,32)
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
        x=x.permute(0,2,3,4,1)
        # print('backlinearqianshape')
        # print(x.shape)
        x=self.xbacklinear(x)
        x=x.permute(0,4,1,2,3)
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
    内存优化版本的时空扩散变换器，专注于UNet结构优化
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
        # memory_efficient=True,  # 是否启用内存优化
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
        # self.memory_efficient = memory_efficient
        self.final_proj = nn.Conv3d(160, 32, kernel_size=1, stride=1, padding=0)
        self.patch_t = patch_t
        # self.h = patch_size
        # self.w = patch_size
        self.patch_size=patch_size
        # 输入嵌入
        # self.x_embedder = InputEmbedder(in_channels, hidden_size, bias=True)
        patch_dim = in_channels * patch_size ** 2
        # tubelet_dim=
        self.x_embedder = nn.Sequential(
            Rearrange('b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', pt=self.patch_t, ph=self.patch_size, pw=self.patch_size),
            nn.Linear(128,640)
        )
        # self.context_processor=nn.Conv3d(in_channels=32, out_channels=32, kernel_size=(1, 1, 1), stride=1,padding=0)
        # num_patches = (input_size // patch_size) ** 2
        # self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, num_patches, hidden_size))
        self.pos_embedding = nn.Linear(hidden_size, hidden_size)  # 动态编码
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
                # time_length=time_length,
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                # posemb_type=posemb_type,
                # attn_type=attn_type,
                # memory_efficient=memory_efficient
            ) for _ in range(depth[0])
        ])
        
        # 下采样层
        # self.down1_2 = Downsample3D(hidden_size)
        self.down1_2 = DownsampleWithDimConversion(hidden_size, patch_t, patch_size)

        # Encoder - level 2
        self.encoder_level_2 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 2, 
                # input_size=input_size // 2, 
                # time_length=time_length,
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                # posemb_type=posemb_type,
                # attn_type=attn_type,
                # memory_efficient=memory_efficient
            ) for _ in range(depth[1])
        ])
        
        # 下采样层
        # self.down2_3 = Downsample3D(hidden_size * 2)
        self.down2_3 = DownsampleWithDimConversion(hidden_size * 2, patch_t, patch_size)
        # Latent space
        self.latent = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 4, 
                # input_size=input_size // 4, 
                # time_length=time_length,
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                # posemb_type=posemb_type,
                # attn_type=attn_type,
                # memory_efficient=memory_efficient
            ) for _ in range(depth[2])
        ])

        # Decoder - level 2
        # self.up3_2 = Upsample3D(hidden_size * 4)
        self.up3_2 = UpsampleWithDimConversion(hidden_size*4, patch_t, patch_size)
        self.reduce_chan_level2 = nn.Conv3d(hidden_size * 6, hidden_size * 2, kernel_size=1, bias=True)
        self.decoder_level_2 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size * 2, 
                # input_size=input_size // 2, 
                # time_length=time_length,
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                # posemb_type=posemb_type,
                # attn_type=attn_type,
                # memory_efficient=memory_efficient
            ) for _ in range(depth[3])
        ])

        # Decoder - level 1
        # self.up2_1 = Upsample3D(hidden_size * 2)
        self.up2_1 = UpsampleWithDimConversion(hidden_size*2, patch_t, patch_size)
        self.reduce_chan_level1 = nn.Conv3d(hidden_size * 3, hidden_size, kernel_size=1, bias=True)
        self.decoder_level_1 = nn.ModuleList([
            ST_DiTBlock(
                dim=hidden_size, 
                # input_size=input_size, 
                # time_length=time_length,
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                # posemb_type=posemb_type,
                # attn_type=attn_type,
                # memory_efficient=memory_efficient
            ) for _ in range(depth[4])
        ])

        # 输出层
        self.return_bcthw = BTSDToBCTHWConverter(patch_t,patch_size)
        self.final_layer = FinalLayer(hidden_size)
        
        # 初始化权重
        self.initialize_weights()
        
        # 显示模型配置
        print(f"ST_DiT配置: 输入={input_sizeh}x{input_sizew}x{time_length}, 通道={in_channels}->{self.out_channels}")
        print(f"隐藏维度={hidden_size}, 头数={num_heads}, 层深度={depth}")
        # print(f"内存优化模式: {memory_efficient}")
        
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
        # 嵌入输入
        first_key = list(context.keys())[0]

        cond = context[first_key]
        # cond = self.context_processor(cond)
        # print(cond.shape)
        # cond = self.cond_proj(cond)
        #print('condtouyinghoushape')
        #print(cond.shape)
        
        # x = x + cond
        x = torch.cat([cond,x], dim=2)
        #print('xcondshape')
        #print(x.shape)
        x = self.x_embedder(x)
        # print('xcondembshape')
        # print(x.shape)
        # B, T, S, D = x.shape
        # positions = torch.arange(S, device=x.device).float()
        # # 线性层输出形状为[S, D]
        # pos_embedding = self.pos_embedding(positions)  # 形状为[S, D]
        # # 重塑为[1, 1, S, D]用于广播
        # pos_embedding = pos_embedding.unsqueeze(0).unsqueeze(0)  # 形状变为[1, 1, S, D]
        # x += pos_embedding
        
        # # x += self.pos_embedding
        # x = self.dropout(x)
        # print('xcondposshape')
        # print(x.shape)#(8,5,64,256)

        t_emb = self.t_embedder(t)
        # print('tembshape')
        # print(t_emb.shape)
        
        t_emb_level1 = t_emb
        t_emb_level2 = self.t_emb_proj_level2(t_emb)
        t_emb_level3 = self.t_emb_proj_level3(t_emb)
        

        # 选择是否使用梯度检查点
        # use_gradient_checkpointing = self.memory_efficient and self.training
        
        # Encoder - Level 1
        out_enc_level1 = self._apply_blocks(x, self.encoder_level_1, t_emb_level1)
        # print('enc1outshape')
        # print(out_enc_level1.shape)
        # Downsample to Level 2
        inp_enc_level2,dh,dw = self.down1_2(out_enc_level1,self.input_sizeh//self.patch_size,self.input_sizew//self.patch_size)
        # print('enc1out下采样shape')
        # print(inp_enc_level2.shape)
        # Encoder - Level 2
        out_enc_level2 = self._apply_blocks(inp_enc_level2, self.encoder_level_2, t_emb_level2)
        # print('enc2outshape')
        # print(out_enc_level2.shape)
        
        # Downsample to Level 3 (latent)
        inp_enc_level3,dh2,dw2 = self.down2_3(out_enc_level2,dh*2//self.patch_size,dw*2//self.patch_size)
        # print('enc2out下采样shape')
        # print(inp_enc_level3.shape)
        # Latent processing
        latent = self._apply_blocks(inp_enc_level3, self.latent, t_emb_level3)
        # print('latentshape')
        # print(latent.shape)
        
        # Decoder - Level 2
        inp_dec_level2,dh1,dw1 = self.up3_2(latent,dh2,dw2)
        # print('latent上采样shape')
        # print(inp_dec_level2.shape)
        inp_dec_level2 = inp_dec_level2 + out_enc_level2
        
        # 处理解码器Level 2
        out_dec_level2 = self._apply_blocks(inp_dec_level2, self.decoder_level_2, t_emb_level2)
        # print('out_dec_level2shape')
        # print(out_dec_level2.shape)
        
        # Decoder - Level 1
        inp_dec_level1,dh0,dw0 = self.up2_1(out_dec_level2,dh1,dw1)#inputsize,dh0,dw0
        # print('out_dec_level2上采样shape')
        # print(inp_dec_level1.shape)
        inp_dec_level1 = inp_dec_level1 + out_enc_level1
        
        # 处理解码器Level 1
        out_dec_level1 = self._apply_blocks(inp_dec_level1, self.decoder_level_1, t_emb_level1)
        # print('out_dec_level1shape')
        # print(out_dec_level1.shape)
        # 最终输出 
        out_dec_level1 = self.final_layer(out_dec_level1, t_emb_level1)
        # print('finallayer后的四维shape')
        # print(out_dec_level1.shape)
        out_dec_level1=self.return_bcthw(out_dec_level1,self.input_sizeh//2,self.input_sizew//2)
        # print('换回五维数据shape')
        # print(out_dec_level1.shape)
       
        # x=self.final_proj(out_dec_level1)
        x=out_dec_level1[:,:,12:,:,:]
        return x