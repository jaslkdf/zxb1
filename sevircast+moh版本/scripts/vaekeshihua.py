import os
import h5py
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
import seaborn as sns
from fire import Fire
import warnings

warnings.filterwarnings('ignore')

# 导入修改后的模型定义（6帧自重构版本）
from predauc4 import (
    ImprovedAutoencoderKL3D, ImprovedConv3DEncoder, ImprovedConv3DDecoder,
    normalize_radar_data, denormalize_radar_data
)


class ImprovedVAE6FrameReconstructor:
    def __init__(self, model_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        改进的VAE重建器，支持6帧自重构（无时间压缩版本）

        Args:
            model_path (str): 训练好的模型路径(.ckpt文件)
            device (str): 计算设备
        """
        self.device = device
        self.model = self._load_model(model_path)
        self.model.eval()

    def _load_model(self, model_path):
        """加载训练好的改进VAE模型（6帧自重构版本）"""
        print(f"Loading improved 6-frame model (no temporal compression) from: {model_path}")

        # 创建改进的模型结构（无时间压缩）
        enc = ImprovedConv3DEncoder(in_dim=1, base_channels=64)
        dec = ImprovedConv3DDecoder(out_dim=1, base_channels=64)

        model = ImprovedAutoencoderKL3D(
            encoder=enc,
            decoder=dec,
            encoded_channels=32,
            hidden_width=32,
            kl_weight=0.01,
            learning_rate=1e-4
        )

        # 加载权重
        if model_path.endswith('.ckpt'):
            # PyTorch Lightning checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint['state_dict'])
        else:
            # 普通的state_dict
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)

        model.to(self.device)
        print(f"Improved 6-frame model (no temporal compression) loaded successfully on {self.device}")
        return model

    @torch.no_grad()
    def reconstruct(self, data_tensor, sample_posterior=False):
        """
        重建数据

        Args:
            data_tensor (torch.Tensor): 输入数据 (B, C, T, H, W)
            sample_posterior (bool): 是否从后验分布采样

        Returns:
            tuple: (重建数据, 原始数据, 潜在表示均值, 潜在表示方差, 编码后形状)
        """
        data_tensor = data_tensor.to(self.device)

        # 编码
        mean, log_var = self.model.encode(data_tensor)

        # 解码
        if sample_posterior:
            from predauc4 import sample_from_standard_normal
            z = sample_from_standard_normal(mean, log_var)
        else:
            z = mean

        reconstructed = self.model.decode(z)

        return (reconstructed.cpu(), data_tensor.cpu(),
                mean.cpu(), log_var.cpu(), mean.shape)

    def compute_reconstruction_metrics(self, original, reconstructed):
        """计算重建指标"""
        # 反归一化到原始范围 (0, 65)
        original_denorm = denormalize_radar_data(original)
        reconstructed_denorm = denormalize_radar_data(reconstructed)

        # MSE
        mse = torch.mean((original_denorm - reconstructed_denorm) ** 2).item()

        # MAE
        mae = torch.mean(torch.abs(original_denorm - reconstructed_denorm)).item()

        # PSNR
        max_val = 65.0
        psnr = 20 * torch.log10(max_val / torch.sqrt(torch.tensor(mse))).item()

        # 结构相似性（简化版）
        def ssim_simple(x, y):
            mu_x = torch.mean(x)
            mu_y = torch.mean(y)
            sigma_x = torch.var(x)
            sigma_y = torch.var(y)
            sigma_xy = torch.mean((x - mu_x) * (y - mu_y))

            c1, c2 = 0.01 ** 2, 0.03 ** 2
            ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / \
                   ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
            return ssim.item()

        ssim = ssim_simple(original_denorm.flatten(), reconstructed_denorm.flatten())

        return {
            'MSE': mse,
            'MAE': mae,
            'PSNR': psnr,
            'SSIM': ssim
        }


def load_24frame_and_split_to_6(h5_file, data_key='radar_data', num_samples=5, sample_indices=None):
    """
    从H5文件中加载24帧样本并分割为四个6帧样本

    Args:
        h5_file (str): H5文件路径
        data_key (str): 数据键
        num_samples (int): 样本数量（24帧序列数量）
        sample_indices (list): 指定样本索引

    Returns:
        list: 6帧样本列表，格式为 (B, C, T, H, W)
    """
    print(f"Loading {num_samples} 24-frame samples from {h5_file} and splitting to 6-frame samples")

    with h5py.File(h5_file, 'r') as f:
        data_shape = f[data_key].shape  # (N, 24, 128, 128)
        total_sequences = data_shape[0]

        print(f"Data shape in H5 file: {data_shape}")

        if sample_indices is None:
            # 随机选择样本
            sample_indices = np.random.choice(total_sequences, min(num_samples, total_sequences), replace=False)

        samples_6frame = []
        for idx in sample_indices:
            # 读取24帧数据: (24, 128, 128)
            frames_24 = f[data_key][idx]
            # 归一化
            frames_24_norm = normalize_radar_data(frames_24.astype(np.float32))
            
            # 分割为四个6帧样本
            for split_idx in range(4):
                start_frame = split_idx * 6
                end_frame = start_frame + 6
                frames_6 = frames_24_norm[start_frame:end_frame]  # (6, 128, 128)
                frames_6_tensor = torch.tensor(frames_6, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, 6, 128, 128)

                samples_6frame.append({
                    'data': frames_6_tensor,
                    'original_index': idx,
                    'split_index': split_idx,
                    'description': f"Sample {idx} - Frames {start_frame}:{end_frame}"
                })
            
            print(f"Sample {idx} split into four 6-frame samples: {frames_6_tensor.shape}")

    print(f"Loaded {len(samples_6frame)} 6-frame samples from {len(sample_indices)} 24-frame sequences")
    return samples_6frame


def create_radar_colormap():
    """创建雷达数据的颜色映射"""
    # 基于真实雷达反射率的颜色方案
    colors = [
        '#FFFFFF',  # 0 - 无回波
        '#00FFFF',  # 5 - 浅蓝
        '#0080FF',  # 10 - 蓝色
        '#00FF00',  # 20 - 绿色
        '#80FF00',  # 30 - 黄绿
        '#FFFF00',  # 40 - 黄色
        '#FF8000',  # 50 - 橙色
        '#FF0000',  # 60 - 红色
        '#800000',  # 65 - 深红
    ]
    return ListedColormap(colors)


def visualize_6frame_reconstruction(original, reconstructed, encoded_shape, sample_info, save_path=None):
    """
    可视化6帧自重构结果

    Args:
        original (torch.Tensor): 原始6帧数据 (1, 1, 6, H, W)
        reconstructed (torch.Tensor): 重建6帧数据
        encoded_shape: 编码后形状
        sample_info (dict): 样本信息
        save_path (str): 保存路径
    """
    # 反归一化 - 去除batch和channel维度
    orig_denorm = denormalize_radar_data(original).squeeze(0).squeeze(0)  # (6, H, W)
    recon_denorm = denormalize_radar_data(reconstructed).squeeze(0).squeeze(0)  # (6, H, W)

    # 显示所有6帧
    frame_indices = list(range(6))  # [0, 1, 2, 3, 4, 5]
    
    # 创建布局 3行6列（原始、重建、差异各一行）
    fig = plt.figure(figsize=(18, 9))
    cmap = create_radar_colormap()
    vmin, vmax = 0, 65

    # 第一行：原始帧
    for i, frame_idx in enumerate(frame_indices):
        plt.subplot(3, 6, i + 1)
        plt.imshow(orig_denorm[frame_idx], cmap=cmap, vmin=vmin, vmax=vmax)
        plt.title(f'Original Frame {frame_idx}')
        plt.axis('off')

    # 第二行：重建帧
    for i, frame_idx in enumerate(frame_indices):
        plt.subplot(3, 6, 7 + i)
        plt.imshow(recon_denorm[frame_idx], cmap=cmap, vmin=vmin, vmax=vmax)
        plt.title(f'Reconstructed Frame {frame_idx}')
        plt.axis('off')

    # 第三行：差异图
    for i, frame_idx in enumerate(frame_indices):
        plt.subplot(3, 6, 13 + i)
        diff = torch.abs(orig_denorm[frame_idx] - recon_denorm[frame_idx])
        plt.imshow(diff, cmap='hot', vmin=0, vmax=20)
        plt.title(f'Diff Frame {frame_idx}')
        plt.axis('off')

    # 计算空间压缩比
    spatial_compression = (128 * 128) / (32 * 32)  # 16:1 空间压缩

    # 添加整体标题和压缩信息
    plt.suptitle(f'{sample_info["description"]}: 6-Frame VAE Self-Reconstruction (No Temporal Compression)\n' +
                 f'Shape: {original.shape} → {encoded_shape} → {reconstructed.shape} (Spatial: {spatial_compression:.0f}:1, Temporal: 1:1)',
                 fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"6-frame reconstruction visualization saved to: {save_path}")

    plt.show()


def create_6frame_temporal_profile(original, reconstructed, spatial_point=(64, 64), sample_info=None, save_path=None):
    """
    创建6帧的时间剖面图

    Args:
        original, reconstructed: 6帧数据 (1, 1, 6, H, W)
        spatial_point (tuple): 空间点坐标
        sample_info (dict): 样本信息
        save_path (str): 保存路径
    """
    # 反归一化 - 去除batch和channel维度
    orig_denorm = denormalize_radar_data(original).squeeze(0).squeeze(0)  # (6, H, W)
    recon_denorm = denormalize_radar_data(reconstructed).squeeze(0).squeeze(0)  # (6, H, W)

    y, x = spatial_point

    # 提取时间序列
    orig_ts = orig_denorm[:, y, x].numpy()
    recon_ts = recon_denorm[:, y, x].numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

    # 6帧时间序列
    time_frames = np.arange(6)
    ax1.plot(time_frames, orig_ts, 'bo-', linewidth=2, label='Original', markersize=8)
    ax1.plot(time_frames, recon_ts, 'ro--', linewidth=2, label='Reconstructed', markersize=8)
    ax1.set_xlabel('Time Frame')
    ax1.set_ylabel('Radar Reflectivity (dBZ)')
    ax1.set_title(f'6-Frame Temporal Profile at Point ({y}, {x})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(time_frames)

    # 计算相关系数
    correlation = np.corrcoef(orig_ts, recon_ts)[0, 1]
    ax1.text(0.02, 0.98, f'Correlation: {correlation:.3f}',
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 残差图
    residual = orig_ts - recon_ts
    ax2.bar(time_frames, residual, alpha=0.7, color='red', width=0.6)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.set_xlabel('Time Frame')
    ax2.set_ylabel('Residual (dBZ)')
    ax2.set_title('Reconstruction Residual')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(time_frames)

    # 计算残差统计
    rmse = np.sqrt(np.mean(residual**2))
    ax2.text(0.02, 0.98, f'RMSE: {rmse:.3f}',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    description = sample_info['description'] if sample_info else "6-Frame Sample"
    plt.suptitle(f'{description}: Temporal Profile Analysis', fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Temporal profile saved to: {save_path}")

    plt.show()


def create_compression_analysis_6frame(encoded_shapes, save_path=None):
    """
    创建6帧压缩比分析图

    Args:
        encoded_shapes: 编码后的形状列表
        save_path (str): 保存路径
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 分析编码维度
    samples = range(len(encoded_shapes))

    # 空间压缩分析
    original_spatial_size = 128 * 128  # 原始空间大小
    encoded_spatial_size = 32 * 32  # 编码后空间大小
    spatial_compression_ratio = original_spatial_size / encoded_spatial_size  # 16:1

    # 整体数据压缩分析
    orig_total_size = [6 * 128 * 128 for _ in samples]  # 原始总大小（时间×空间）
    encoded_total_size = [np.prod(shape[2:]) * shape[1] for shape in encoded_shapes]  # 编码后总大小
    total_compression_ratio = [orig / enc for orig, enc in zip(orig_total_size, encoded_total_size)]

    # 压缩比柱状图
    ax1.bar(samples, total_compression_ratio, alpha=0.7, color='blue', label='6-Frame Total')
    ax1.axhline(y=spatial_compression_ratio, color='red', linestyle='--', alpha=0.8,
                label=f'Spatial Only ({spatial_compression_ratio:.0f}:1)')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Compression Ratio')
    ax1.set_title('6-Frame Total Compression Ratio\n(Spatial Only, Temporal: 1:1)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, max(total_compression_ratio) * 1.1)

    # 编码维度分析
    encoded_channels = [shape[1] for shape in encoded_shapes]
    encoded_temporal = [shape[2] for shape in encoded_shapes]
    encoded_height = [shape[3] for shape in encoded_shapes]
    encoded_width = [shape[4] for shape in encoded_shapes]

    x = np.arange(len(samples))
    width = 0.2

    ax2.bar(x - 1.5*width, encoded_channels, width, label='Channels', alpha=0.7)
    ax2.bar(x - 0.5*width, encoded_temporal, width, label='Temporal', alpha=0.7)
    ax2.bar(x + 0.5*width, encoded_height, width, label='Height', alpha=0.7)
    ax2.bar(x + 1.5*width, encoded_width, width, label='Width', alpha=0.7)

    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Dimension Size')
    ax2.set_title('Encoded Dimensions')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle('6-Frame VAE Compression Analysis (No Temporal Compression)', fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Compression analysis saved to: {save_path}")

    plt.show()

    # 打印统计信息
    print(f"Spatial compression ratio: {spatial_compression_ratio:.0f}:1 (128×128 → 32×32)")
    print(f"Temporal compression ratio: 1:1 (6 → 6, no temporal compression)")
    print(f"6-Frame average total compression ratio: {np.mean(total_compression_ratio):.2f}:1")
    print("Note: Total compression = Spatial compression only (temporal dimension preserved)")


def run_6frame_reconstruction_analysis(model_path, h5_file, output_dir="./6frame_reconstruction_results",
                                      data_key='radar_data', num_samples=5, sample_indices=None):
    """
    运行6帧自重构分析

    Args:
        model_path (str): 模型路径
        h5_file (str): 数据文件路径
        output_dir (str): 输出目录
        data_key (str): 数据键
        num_samples (int): 分析样本数量（24帧序列数量）
        sample_indices (list): 指定样本索引
    """
    os.makedirs(output_dir, exist_ok=True)

    # 初始化重建器
    reconstructor = ImprovedVAE6FrameReconstructor(model_path)

    # 加载24帧样本并分割为6帧样本
    samples_6 = load_24frame_and_split_to_6(h5_file, data_key, num_samples, sample_indices)

    all_metrics = []
    encoded_shapes = []

    for i, sample in enumerate(samples_6):
        frames_6 = sample['data']
        sample_info = sample

        print(f"\nProcessing sample {i + 1}/{len(samples_6)}: {sample_info['description']}")
        print(f"6-frame shape: {frames_6.shape}")

        # 重建6帧
        recon_6, orig_6, latent_mean, latent_logvar, encoded_shape = reconstructor.reconstruct(frames_6)

        print(f"Encoded shape: {encoded_shape} (time preserved: {frames_6.shape[2]} → {encoded_shape[2]})")
        encoded_shapes.append(encoded_shape)

        # 计算指标
        metrics = reconstructor.compute_reconstruction_metrics(orig_6, recon_6)
        metrics['original_index'] = sample_info['original_index']
        metrics['split_index'] = sample_info['split_index']
        metrics['description'] = sample_info['description']
        all_metrics.append(metrics)

        print(f"Reconstruction metrics:")
        for key, value in metrics.items():
            if key not in ['original_index', 'split_index', 'description']:
                print(f"  {key}: {value:.4f}")

        # 创建可视化
        sample_output_dir = os.path.join(output_dir, f"sample_{sample_info['original_index']}_split_{sample_info['split_index']}")
        os.makedirs(sample_output_dir, exist_ok=True)

        # 6帧重建对比图
        visualize_6frame_reconstruction(
            orig_6, recon_6, encoded_shape, sample_info,
            save_path=os.path.join(sample_output_dir, "6frame_reconstruction.png")
        )

        # 时间剖面图
        create_6frame_temporal_profile(
            orig_6, recon_6, sample_info=sample_info,
            save_path=os.path.join(sample_output_dir, "temporal_profile.png")
        )

    # 创建压缩分析图
    create_compression_analysis_6frame(
        encoded_shapes,
        save_path=os.path.join(output_dir, "compression_analysis.png")
    )

    # 保存指标统计
    import pandas as pd
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(os.path.join(output_dir, "6frame_metrics.csv"), index=False)

    # 打印整体统计
    print("\n" + "=" * 60)
    print("6-FRAME SELF-RECONSTRUCTION STATISTICS (NO TEMPORAL COMPRESSION)")
    print("=" * 60)

    for metric in ['MSE', 'MAE', 'PSNR', 'SSIM']:
        values = [m[metric] for m in all_metrics]
        print(f"{metric}: Mean={np.mean(values):.4f}, Std={np.std(values):.4f}, "
              f"Min={np.min(values):.4f}, Max={np.max(values):.4f}")

    # 创建指标分布图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    metrics_to_plot = ['MSE', 'MAE', 'PSNR', 'SSIM']

    for i, metric in enumerate(metrics_to_plot):
        row, col = i // 2, i % 2
        values = [m[metric] for m in all_metrics]
        
        # 区分四个6帧分割
        colors = ['red', 'blue', 'green', 'orange']
        labels = ['Frames 0:6', 'Frames 6:12', 'Frames 12:18', 'Frames 18:24']
        
        for split_idx in range(4):
            values_split = [m[metric] for m in all_metrics if m['split_index'] == split_idx]
            x_split = [j for j, m in enumerate(all_metrics) if m['split_index'] == split_idx]
            
            axes[row, col].scatter(x_split, values_split, alpha=0.7, 
                                 label=labels[split_idx], s=50, color=colors[split_idx])

        axes[row, col].set_xlabel('Sample Index')
        axes[row, col].set_ylabel(metric)
        axes[row, col].set_title(f'{metric} Distribution')
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)

    plt.suptitle('6-Frame Self-Reconstruction Metrics Distribution', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metrics_distribution.png"), dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nAll results saved to: {output_dir}")


# 主函数
def main(model_path="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/last.ckpt",
         h5_file="/gpfs/home/E23301254/vil/sevir/sevir.h5",
         output_dir="/gpfs/home/E23301254/sevircast/6frame_reconstruction_results",
         data_key='radar_data', num_samples=5, sample_indices=None):
    """
    主函数：6帧VAE自重构可视化

    Args:
        model_path (str): 训练好的模型路径 (last.ckpt)
        h5_file (str): 雷达数据文件路径
        output_dir (str): 输出目录
        data_key (str): 数据键名
        num_samples (int): 分析样本数量（24帧序列数量，将产生4倍的6帧样本）
        sample_indices (list): 指定样本索引（可选）
    """

    print("6-Frame VAE Self-Reconstruction Visualization (No Temporal Compression)")
    print("=" * 60)
    print(f"Model path: {model_path}")
    print(f"Data file: {h5_file}")
    print(f"Output directory: {output_dir}")
    print(f"Number of 24-frame sequences: {num_samples}")
    print(f"Number of 6-frame samples to analyze: {num_samples * 4}")
    print("Analysis: 6-frame self-reconstruction from 24-frame sequences")
    print("Note: Each 24-frame sequence split into four 6-frame samples")
    print("Note: Time frames preserved during encoding/decoding (only spatial compression)")

    run_6frame_reconstruction_analysis(
        model_path=model_path,
        h5_file=h5_file,
        output_dir=output_dir,
        data_key=data_key,
        num_samples=num_samples,
        sample_indices=sample_indices
    )


if __name__ == "__main__":
    Fire(main)