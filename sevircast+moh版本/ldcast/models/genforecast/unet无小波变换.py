import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

import einops


class TimePositionalEncoding(nn.Module):
    """改进的时间位置编码，支持历史/未来帧区分"""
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
        
        # 注册为buffer
        self.register_buffer('pe', pe)
        
        # 添加帧类型嵌入（历史 vs 未来）
        self.frame_type_embedding = nn.Parameter(torch.randn(2, d_model) * 0.02)
        
    def forward(self, x, is_history_mask=None):
        """
        参数:
        x: 形状为 (B, T, S, D) 的输入张量
        is_history_mask: 形状为 (B, T) 的布尔掩码，True表示历史帧
        """
        B, T, S, D = x.shape
        
        # 获取对应长度的位置编码
        pos_encoding = self.pe[:T, :].unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
        pos_encoding = pos_encoding.expand(B, T, S, D)
        
        # 添加帧类型编码
        if is_history_mask is not None:
            frame_type_enc = torch.zeros_like(pos_encoding)
            for b in range(B):
                for t in range(T):
                    if is_history_mask[b, t]:
                        frame_type_enc[b, t, :, :] = self.frame_type_embedding[0]  # 历史帧
                    else:
                        frame_type_enc[b, t, :, :] = self.frame_type_embedding[1]  # 未来帧
            pos_encoding = pos_encoding + frame_type_enc
        
        return x + pos_encoding


class CrossAttention(nn.Module):
    """交叉注意力模块，用于历史-未来帧交互"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, context):
        """
        x: 查询张量 (未来帧) [B, T_future, S, D]
        context: 键值张量 (历史帧) [B, T_history, S, D]
        """
        B, T_q, S, D = x.shape
        B, T_k, S, D = context.shape
        
        # 重塑为 [B*S, T, D] 以便进行注意力计算
        x = rearrange(x, 'b t s d -> (b s) t d')
        context = rearrange(context, 'b t s d -> (b s) t d')
        
        # 计算查询、键、值
        q = self.to_q(x)  # [B*S, T_future, inner_dim]
        k, v = self.to_kv(context).chunk(2, dim=-1)  # [B*S, T_history, inner_dim]
        
        # 重排为多头格式
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)
        
        # 计算注意力
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        # 聚合
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
        # 恢复形状
        out = rearrange(out, '(b s) t d -> b t s d', b=B, s=S)
        
        return out


class HistoryFusionGate(nn.Module):
    """历史信息融合门控机制"""
    def __init__(self, dim):
        super().__init__()
        self.gate_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        
    def forward(self, future_feat, history_feat):
        """
        future_feat: 未来帧特征 [B, T_future, S, D]
        history_feat: 历史帧融合特征 [B, T_future, S, D]
        """
        # 计算门控权重
        combined = torch.cat([future_feat, history_feat], dim=-1)
        gate = self.gate_proj(combined)
        
        # 门控融合
        fused = gate * history_feat + (1 - gate) * future_feat
        
        return fused


class TemporalAttention(nn.Module):
    """改进的时间维度注意力，支持历史/未来掩码"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, attn_mask=None):
        b, t, s, d = x.shape
        
        x = rearrange(x, 'b t s d -> (b s) t d')
        
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        # 应用注意力掩码（如果有）
        if attn_mask is not None:
            # attn_mask: [B, T, T]，需要扩展到 [B*S, heads, T, T]
            mask_expanded = attn_mask.unsqueeze(1).repeat(1, s, 1, 1)  # [B, S, T, T]
            mask_expanded = rearrange(mask_expanded, 'b s t1 t2 -> (b s) t1 t2')
            mask_expanded = mask_expanded.unsqueeze(1).expand(-1, self.heads, -1, -1)
            dots = dots.masked_fill(~mask_expanded, float('-inf'))
        
        attn = dots.softmax(dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
        out = rearrange(out, '(b s) t d -> b t s d', b=b, s=s)
        
        return out


class SpatialAttention(nn.Module):
    """空间维度的自注意力机制"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        b, t, s, d = x.shape
        
        x = rearrange(x, 'b t s d -> (b t) s d')
        
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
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
    """Embeds scalar timesteps into vector representations."""
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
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


class Enhanced_ST_DiTBlock(nn.Module):
    """
    增强版时空DiT块，集成历史信息融合
    """
    def __init__(self, dim, num_heads, dim_head=64, mlp_ratio=4.0, use_cross_attn=True):
        super().__init__()
        self.dim = dim
        self.use_cross_attn = use_cross_attn
        
        # 归一化层
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        
        # 注意力层
        self.temporal_attn = TemporalAttention(dim, num_heads, dim_head, dropout=0.0)
        self.spatial_attn = SpatialAttention(dim, num_heads, dim_head, dropout=0.0)
        
        # 交叉注意力层（用于历史信息融合）
        if use_cross_attn:
            self.norm_cross = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.cross_attn = CrossAttention(dim, num_heads, dim_head, dropout=0.0)
            self.fusion_gate = HistoryFusionGate(dim)
        
        # 前馈网络
        self.ff = MemoryEfficientFeedForward(dim, mlp_ratio)
        
        # AdaLN调制
        # 根据是否使用交叉注意力调整参数数量
        num_modulations = 12 if use_cross_attn else 9  # 时间、空间、交叉、MLP各3个参数
        self.adaLN_modulation = nn.Linear(dim, num_modulations * dim)
        
    def forward(self, x, t_emb, history_context=None, attn_mask=None):
        """
        x: (B, T, S, D) 当前特征
        t_emb: (B, D) 时间嵌入
        history_context: (B, T_history, S, D) 历史特征上下文
        attn_mask: (B, T, T) 注意力掩码
        """
        # 获取调制参数
        if self.use_cross_attn and history_context is not None:
            (shift_time, scale_time, gate_time, 
             shift_space, scale_space, gate_space,
             shift_cross, scale_cross, gate_cross,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(t_emb).chunk(12, dim=1)
        else:
            (shift_time, scale_time, gate_time,
             shift_space, scale_space, gate_space,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(t_emb).chunk(9, dim=1)
        
        # 扩展维度以匹配输入
        gate_time = gate_time.unsqueeze(1).unsqueeze(1)
        gate_space = gate_space.unsqueeze(1).unsqueeze(1)
        gate_mlp = gate_mlp.unsqueeze(1).unsqueeze(1)
        shift_time = shift_time.unsqueeze(1).unsqueeze(1)
        scale_time = scale_time.unsqueeze(1).unsqueeze(1)
        shift_space = shift_space.unsqueeze(1).unsqueeze(1)
        scale_space = scale_space.unsqueeze(1).unsqueeze(1)
        shift_mlp = shift_mlp.unsqueeze(1).unsqueeze(1)
        scale_mlp = scale_mlp.unsqueeze(1).unsqueeze(1)
        
        # 时间注意力
        normed_x1 = self.norm1(x)
        modulated_x1 = normed_x1 * (1 + scale_time) + shift_time
        attn_out1 = self.temporal_attn(modulated_x1, attn_mask)
        x = x + gate_time * attn_out1
        
        # 空间注意力
        normed_x2 = self.norm2(x)
        modulated_x2 = normed_x2 * (1 + scale_space) + shift_space
        attn_out2 = self.spatial_attn(modulated_x2)
        x = x + gate_space * attn_out2
        
        # 交叉注意力（历史信息融合）
        if self.use_cross_attn and history_context is not None:
            gate_cross = gate_cross.unsqueeze(1).unsqueeze(1)
            shift_cross = shift_cross.unsqueeze(1).unsqueeze(1)
            scale_cross = scale_cross.unsqueeze(1).unsqueeze(1)
            
            normed_x_cross = self.norm_cross(x)
            modulated_x_cross = normed_x_cross * (1 + scale_cross) + shift_cross
            cross_out = self.cross_attn(modulated_x_cross, history_context)
            
            # 使用门控融合
            x = x + gate_cross * cross_out
        
        # 前馈网络
        normed_x3 = self.norm3(x)
        modulated_x3 = normed_x3 * (1 + scale_mlp) + shift_mlp
        ff_out = self.ff(modulated_x3)
        x = x + gate_mlp * ff_out
        
        return x


class HistoryEncoder(nn.Module):
    """专门的历史信息编码器"""
    def __init__(self, dim, num_layers=2, num_heads=8):
        super().__init__()
        self.layers = nn.ModuleList([
            Enhanced_ST_DiTBlock(dim, num_heads, use_cross_attn=False) 
            for _ in range(num_layers)
        ])
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, history_feat, t_emb):
        """
        history_feat: (B, T_history, S, D)
        t_emb: (B, D)
        """
        for layer in self.layers:
            history_feat = layer(history_feat, t_emb, history_context=None)
        
        # 最终投影
        history_feat = self.proj(history_feat)
        
        return history_feat


class BTSDToBCTHWConverter(nn.Module):
    """将(B,T,S,D)格式转换为(B,C,T,H,W)格式"""
    def __init__(self, patch_t, patch_size):
        super().__init__()
        self.patch_t = patch_t
        self.patch_size = patch_size
        self.xbacklinear = nn.Linear(160, 32)
        
    def forward(self, x, h, w):
        B, T, S, D = x.shape
        assert S == h * w, f"空间维度不匹配: S={S}, h*w={h*w}"
        
        patch_dim = self.patch_t * self.patch_size * self.patch_size
        C = D // patch_dim
        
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
    """最终输出层"""
    def __init__(self, hidden_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
    def forward(self, x, c):
        B, T, S, D = x.shape
        
        x_reshaped = x.reshape(-1, D)
        x_norm = self.norm_final(x_reshaped)
        x_norm = x_norm.reshape(B, T, S, D)
        
        shift_scale = self.adaLN_modulation(c)
        shift, scale = shift_scale.chunk(2, dim=1)
        
        shift = shift.unsqueeze(1).unsqueeze(1)
        scale = scale.unsqueeze(1).unsqueeze(1)
        
        x = x_norm * (1 + scale) + shift
        
        return x


class Downsample3D(nn.Module):
    """3D下采样模块"""
    def __init__(self, n_feat):
        super(Downsample3D, self).__init__()
        self.body = nn.Sequential(
            nn.Conv3d(n_feat, n_feat * 2, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
        )
    
    def forward(self, x):
        return self.body(x)


class Upsample3D(nn.Module):
    """3D上采样模块"""
    def __init__(self, n_feat):
        super(Upsample3D, self).__init__()
        self.body = nn.Sequential(
            nn.Conv3d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Upsample(scale_factor=(1, 2, 2), mode='nearest')
        )
    
    def forward(self, x):
        return self.body(x)


class DimensionConverter(nn.Module):
    """维度转换器"""
    def __init__(self, patch_t, patch_size):
        super(DimensionConverter, self).__init__()
        self.t = patch_t
        self.patch_size = patch_size
        
    def to_bcthw(self, x, h, w):
        b, t, s, d = x.shape
        patch_dim = self.t * self.patch_size * self.patch_size
        c = d // patch_dim
        
        x = rearrange(
            x, 
            'b t (h w) (pt ph pw c) -> b c (t pt) (h ph) (w pw)', 
            h=h, w=w, pt=self.t, ph=self.patch_size, pw=self.patch_size, c=c
        )
        
        return x
    
    def to_btsd(self, x):
        x = rearrange(
            x, 
            'b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', 
            pt=self.t, ph=self.patch_size, pw=self.patch_size
        )
        
        return x


class DownsampleWithDimConversion(nn.Module):
    """结合维度转换的下采样模块"""
    def __init__(self, dim, patch_t, patch_size):
        super(DownsampleWithDimConversion, self).__init__()
        self.converter = DimensionConverter(patch_t, patch_size)
        
        patch_dim = patch_t * patch_size * patch_size
        n_feat = dim // patch_dim
        
        self.downsample = Downsample3D(n_feat)
    
    def forward(self, x, h, w):
        x_bcthw = self.converter.to_bcthw(x, h, w)
        x_downsampled = self.downsample(x_bcthw)
        x_btsd = self.converter.to_btsd(x_downsampled)
        
        return x_btsd, h//2, w//2


class UpsampleWithDimConversion(nn.Module):
    """结合维度转换的上采样模块"""
    def __init__(self, dim, patch_t, patch_size):
        super(UpsampleWithDimConversion, self).__init__()
        self.converter = DimensionConverter(patch_t, patch_size)
        
        patch_dim = patch_t * patch_size * patch_size
        n_feat = dim // patch_dim
        
        self.upsample = Upsample3D(n_feat)
    
    def forward(self, x, h, w):
        x_bcthw = self.converter.to_bcthw(x, h, w)
        x_upsampled = self.upsample(x_bcthw)
        x_btsd = self.converter.to_btsd(x_upsampled)
        
        return x_btsd, h*2, w*2


class ST_DiT(nn.Module):
    """
    增强版时空扩散变换器，集成深度历史信息融合
    """
    def __init__(
        self,
        input_sizeh=32,
        input_sizew=32,
        time_length=5,
        in_channels=32,
        hidden_size=640,
        patch_t=1,
        patch_size=2,
        num_frames=5,
        emb_dropout=0.,
        depth=[2, 3, 4, 3, 2],
        num_heads=8,
        mlp_ratio=4.0,
        learn_sigma=False,
        posemb_type='rope2d',
        attn_type='v2',
        out_channels=None,
        context_channels=None,
        time_pos_encoding='sinusoidal',
        history_frames=12,  # 历史帧数量
        future_frames=12,   # 未来帧数量
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.history_frames = history_frames
        self.future_frames = future_frames
        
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
        
        # 输入嵌入 - 分离历史和未来的嵌入
        self.x_embedder = nn.Sequential(
            Rearrange('b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', 
                     pt=self.patch_t, ph=self.patch_size, pw=self.patch_size),
            nn.Linear(128, 640)
        )
        
        # 历史信息专用嵌入
        self.history_embedder = nn.Sequential(
            Rearrange('b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', 
                     pt=self.patch_t, ph=self.patch_size, pw=self.patch_size),
            nn.Linear(128, 640)
        )
        
        # 改进的时间位置编码
        if time_pos_encoding == 'sinusoidal':
            self.time_pos_encoding = TimePositionalEncoding(hidden_size, max_len=100)
            print("使用增强的正弦余弦时间位置编码")
        else:
            self.time_pos_encoding = None
            print("未使用时间位置编码")
        
        # 历史信息编码器
        self.history_encoder = HistoryEncoder(hidden_size, num_layers=2, num_heads=num_heads)
        
        # 历史信息多尺度特征提取 - 修复维度匹配问题
        # 每个层级的历史特征维度应该与当前层级的特征维度一致
        # 使用相同输入输出维度的线性层来进行特征变换，提升融合效果
        self.history_projectors = nn.ModuleDict({
            'level1': nn.Linear(hidden_size, hidden_size),      # 640 -> 640
            'level2': nn.Linear(hidden_size * 2, hidden_size * 2),  # 1280 -> 1280
            'level3': nn.Linear(hidden_size * 4, hidden_size * 4),  # 2560 -> 2560
        })
        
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
        
        # Encoder - level 1 (使用增强块)
        self.encoder_level_1 = nn.ModuleList([
            Enhanced_ST_DiTBlock(
                dim=hidden_size, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                use_cross_attn=True,  # 启用交叉注意力
            ) for _ in range(depth[0])
        ])
        
        # 下采样层
        self.down1_2 = DownsampleWithDimConversion(hidden_size, patch_t, patch_size)

        # Encoder - level 2
        self.encoder_level_2 = nn.ModuleList([
            Enhanced_ST_DiTBlock(
                dim=hidden_size * 2, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                use_cross_attn=True,
            ) for _ in range(depth[1])
        ])
        
        # 下采样层
        self.down2_3 = DownsampleWithDimConversion(hidden_size * 2, patch_t, patch_size)
        
        # Latent space
        self.latent = nn.ModuleList([
            Enhanced_ST_DiTBlock(
                dim=hidden_size * 4, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                use_cross_attn=True,
            ) for _ in range(depth[2])
        ])

        # Decoder - level 2
        self.up3_2 = UpsampleWithDimConversion(hidden_size*4, patch_t, patch_size)
        self.reduce_chan_level2 = nn.Conv3d(hidden_size * 6, hidden_size * 2, kernel_size=1, bias=True)
        self.decoder_level_2 = nn.ModuleList([
            Enhanced_ST_DiTBlock(
                dim=hidden_size * 2, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                use_cross_attn=True,
            ) for _ in range(depth[3])
        ])

        # Decoder - level 1
        self.up2_1 = UpsampleWithDimConversion(hidden_size*2, patch_t, patch_size)
        self.reduce_chan_level1 = nn.Conv3d(hidden_size * 3, hidden_size, kernel_size=1, bias=True)
        self.decoder_level_1 = nn.ModuleList([
            Enhanced_ST_DiTBlock(
                dim=hidden_size, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                use_cross_attn=True,
            ) for _ in range(depth[4])
        ])

        # 输出层
        self.return_bcthw = BTSDToBCTHWConverter(patch_t, patch_size)
        self.final_layer = FinalLayer(hidden_size)
        
        # 初始化权重
        self.initialize_weights()
        
        # 显示模型配置
        print(f"Enhanced ST_DiT配置: 输入={input_sizeh}x{input_sizew}x{time_length}")
        print(f"历史帧={history_frames}, 未来帧={future_frames}")
        print(f"隐藏维度={hidden_size}, 头数={num_heads}, 层深度={depth}")
        print(f"集成了深度历史信息融合机制")
        
        n_params = sum(p.numel() for p in self.parameters())
        print(f"参数量: {n_params/1e6:.2f}M")

    def initialize_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 时间嵌入器特殊初始化
        if hasattr(self.t_embedder, 'mlp'):
            for i in [0, 2]:
                if i < len(self.t_embedder.mlp) and isinstance(self.t_embedder.mlp[i], nn.Linear):
                    nn.init.normal_(self.t_embedder.mlp[i].weight, std=0.02)
        
        # 时间嵌入投影层
        for layer_name in ['t_emb_proj_level2', 't_emb_proj_level3']:
            if hasattr(self, layer_name):
                layer = getattr(self, layer_name)
                if hasattr(layer, 'weight'):
                    nn.init.normal_(layer.weight, std=0.02)
                    if hasattr(layer, 'bias') and layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        
        n_params = sum(p.numel() for p in self.parameters())
        print(f"增强模型初始化完成，参数量: {n_params/1e6:.2f}M")

    def _apply_blocks_with_history(self, x, blocks, t_emb, history_context=None, level='level1'):
        """
        应用块序列，包含历史信息融合
        """
        # 为历史上下文投影到相应层级的维度
        if history_context is not None and level in self.history_projectors:
            projected_history = self.history_projectors[level](history_context)
        else:
            projected_history = history_context
            
        for block in blocks:
            x = block(x, t_emb, projected_history)
        return x
        
    def forward(self, x, t, context=None):
        """
        增强版前向传播，集成深度历史信息融合
        
        参数:
        x: (B, C, T, H, W) 未来帧的噪声输入
        t: (B,) 扩散时间步
        context: 包含历史帧的字典
        """
        # 获取历史帧
        first_key = list(context.keys())[0]
        history_frames = context[first_key]  # (B, C, T_history, H, W)
        
        B = x.shape[0]
        
        # 分别嵌入历史帧和未来帧
        history_feat = self.history_embedder(history_frames)  # (B, T_history, S, D)
        future_feat = self.x_embedder(x)  # (B, T_future, S, D)
        
        # 创建历史/未来掩码用于位置编码
        if self.time_pos_encoding is not None:
            # 为历史帧创建掩码
            history_mask = torch.ones(B, self.history_frames, dtype=torch.bool, device=x.device)
            future_mask = torch.zeros(B, self.future_frames, dtype=torch.bool, device=x.device)
            
            # 应用时间位置编码
            history_feat = self.time_pos_encoding(history_feat, history_mask)
            future_feat = self.time_pos_encoding(future_feat, future_mask)
            
        # 添加dropout
        history_feat = self.dropout(history_feat)
        future_feat = self.dropout(future_feat)
        
        # 处理扩散时间步嵌入
        t_emb = self.t_embedder(t)
        
        # 历史信息编码 - 提取更丰富的历史特征
        encoded_history = self.history_encoder(history_feat, t_emb)
        
        # 为不同层级创建时间嵌入
        t_emb_level1 = t_emb
        t_emb_level2 = self.t_emb_proj_level2(t_emb)
        t_emb_level3 = self.t_emb_proj_level3(t_emb)
        
        # Encoder - Level 1 (融合历史信息)
        out_enc_level1 = self._apply_blocks_with_history(
            future_feat, self.encoder_level_1, t_emb_level1, 
            encoded_history, 'level1'
        )
        
        # 下采样到 Level 2
        inp_enc_level2, dh, dw = self.down1_2(out_enc_level1, 
                                               self.input_sizeh//self.patch_size, 
                                               self.input_sizew//self.patch_size)
        
        # 同时下采样历史特征以保持维度一致
        encoded_history_l2, _, _ = self.down1_2(encoded_history, 
                                                 self.input_sizeh//self.patch_size, 
                                                 self.input_sizew//self.patch_size)
        
        # Encoder - Level 2
        out_enc_level2 = self._apply_blocks_with_history(
            inp_enc_level2, self.encoder_level_2, t_emb_level2, 
            encoded_history_l2, 'level2'
        )
        
        # 下采样到 Level 3
        inp_enc_level3, dh2, dw2 = self.down2_3(out_enc_level2, dh*2//self.patch_size, dw*2//self.patch_size)
        encoded_history_l3, _, _ = self.down2_3(encoded_history_l2, dh*2//self.patch_size, dw*2//self.patch_size)
        
        # Latent processing (融合历史信息)
        latent = self._apply_blocks_with_history(
            inp_enc_level3, self.latent, t_emb_level3, 
            encoded_history_l3, 'level3'
        )
        
        # Decoder - Level 2
        inp_dec_level2, dh1, dw1 = self.up3_2(latent, dh2, dw2)
        inp_dec_level2 = inp_dec_level2 + out_enc_level2
        
        out_dec_level2 = self._apply_blocks_with_history(
            inp_dec_level2, self.decoder_level_2, t_emb_level2, 
            encoded_history_l2, 'level2'
        )
        
        # Decoder - Level 1
        inp_dec_level1, dh0, dw0 = self.up2_1(out_dec_level2, dh1, dw1)
        inp_dec_level1 = inp_dec_level1 + out_enc_level1
        
        out_dec_level1 = self._apply_blocks_with_history(
            inp_dec_level1, self.decoder_level_1, t_emb_level1, 
            encoded_history, 'level1'
        )
        
        # 最终输出
        out_dec_level1 = self.final_layer(out_dec_level1, t_emb_level1)
        
        # 转换回(B,C,T,H,W)格式
        output = self.return_bcthw(out_dec_level1, self.input_sizeh//2, self.input_sizew//2)
        
        return output