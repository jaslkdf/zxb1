import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import matplotlib.animation as animation
from pathlib import Path
import os

# 创建输出目录
output_dir = Path("visualwannan")
output_dir.mkdir(exist_ok=True)

# VIL配色方案
VIL_COLORS = [[0.270, 0.270, 0.270],
 [0.30196078431372547, 0.30196078431372547, 0.30196078431372547],
[0.1568627450980392, 0.7450980392156863, 0.1568627450980392],
[0.09803921568627451, 0.5882352941176471, 0.09803921568627451],
[0.0392156862745098, 0.4117647058823529, 0.0392156862745098],
[0.0392156862745098, 0.29411764705882354, 0.0392156862745098],
[0.9607843137254902, 0.9607843137254902, 0.0],
[0.9294117647058824, 0.6745098039215687, 0.0],
[0.9411764705882353, 0.43137254901960786, 0.0],
[0.6274509803921569, 0.0, 0.0],
[0.9058823529411765, 0.0, 1.0]]

VIL_LEVELS = [0.0, 16.0, 31.0, 59.0, 74.0, 100.0, 133.0, 160.0, 181.0, 219.0, 255.0]

# 读取h5文件
def load_h5_data(file_path):
    """
    读取h5文件中的降水数据
    """
    with h5py.File(file_path, 'r') as f:
        # 打印文件中的所有键
        print("H5文件中的数据集:", list(f.keys()))
        # 假设数据在第一个键中,你可能需要根据实际情况修改
        key = list(f.keys())[0]
        data = f[key][:]
        print(f"数据形状: {data.shape}")
        print(f"数据范围: [{data.min():.2f}, {data.max():.2f}]")
    return data

# 创建VIL配色方案
def create_vil_colormap():
    """
    创建VIL(垂直积分液态水含量)配色方案
    使用提供的VIL_COLORS和VIL_LEVELS
    """
    # 归一化颜色级别到[0, 1]
    norm_levels = np.array(VIL_LEVELS) / 255.0
    
    # 创建自定义colormap
    cmap = LinearSegmentedColormap.from_list(
        'vil', 
        list(zip(norm_levels, VIL_COLORS)),
        N=256
    )
    
    # 创建BoundaryNorm用于离散化显示
    norm = BoundaryNorm(VIL_LEVELS, cmap.N)
    
    return cmap, norm

# 方案1: 保存每个样本的所有帧为一张大图
def visualize_sample_grid(data, sample_idx, cmap, norm, save_path):
    """
    将一个样本的25帧显示在5x5网格中
    """
    n_frames = data.shape[3]
    n_cols = 5
    n_rows = (n_frames + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 15))
    fig.suptitle(f'样本 {sample_idx} - VIL数据 (共{n_frames}帧)', fontsize=16, fontproperties='SimHei')
    
    for i in range(n_frames):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        
        im = ax.imshow(data[sample_idx, :, :, i], cmap=cmap, norm=norm)
        ax.set_title(f'第{i+1}帧', fontproperties='SimHei')
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_frames, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        ax.axis('off')
    
    # 添加colorbar
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), label='VIL强度', 
                       shrink=0.8, ticks=VIL_LEVELS)
    cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")

# 方案2: 为每个样本创建GIF动画
def create_sample_animation(data, sample_idx, cmap, norm, save_path):
    """
    为单个样本创建动画GIF
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 初始化
    im = ax.imshow(data[sample_idx, :, :, 0], cmap=cmap, norm=norm,
                  vmin=0, vmax=255, animated=True)
    title = ax.text(0.5, 1.05, '', transform=ax.transAxes, 
                   ha='center', fontsize=12, fontproperties='SimHei')
    ax.axis('off')
    cbar = plt.colorbar(im, ax=ax, label='VIL强度', ticks=VIL_LEVELS)
    cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
    def update(frame):
        im.set_array(data[sample_idx, :, :, frame])
        title.set_text(f'样本 {sample_idx} - 第{frame+1}/{data.shape[3]}帧')
        return [im, title]
    
    ani = animation.FuncAnimation(fig, update, frames=data.shape[3], 
                                 interval=200, blit=True)
    
    ani.save(save_path, writer='pillow', fps=5, dpi=100)
    plt.close()
    print(f"已保存动画: {save_path}")

# 方案3: 显示所有样本的第一帧概览
def visualize_all_samples_first_frame(data, cmap, norm, save_path, max_samples=100):
    """
    显示所有样本的第一帧(如果样本太多,只显示前max_samples个)
    """
    n_samples = min(data.shape[0], max_samples)
    n_cols = 10
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 2*n_rows))
    fig.suptitle(f'所有样本第一帧概览 (共{data.shape[0]}个样本)', 
                fontsize=16, fontproperties='SimHei')
    
    for i in range(n_samples):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        
        ax.imshow(data[i, :, :, 0], cmap=cmap, norm=norm, vmin=0, vmax=255)
        ax.set_title(f'{i}', fontsize=8)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_samples, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存概览图: {save_path}")

# 方案4: 创建样本的时间平均图
def visualize_temporal_mean(data, cmap, norm, save_path, n_samples=50):
    """
    显示每个样本在时间维度上的平均值
    """
    n_samples = min(data.shape[0], n_samples)
    n_cols = 10
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 2*n_rows))
    fig.suptitle('样本时间平均VIL强度', fontsize=16, fontproperties='SimHei')
    
    for i in range(n_samples):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        
        # 计算时间平均
        mean_img = np.mean(data[i, :, :, :], axis=2)
        ax.imshow(mean_img, cmap=cmap, norm=norm, vmin=0, vmax=255)
        ax.set_title(f'{i}', fontsize=8)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_samples, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存时间平均图: {save_path}")

# 主函数
def main(h5_file_path, num_samples_to_visualize=2324, create_animations=False):
    """
    主函数
    
    参数:
    - h5_file_path: h5文件路径
    - num_samples_to_visualize: 要详细可视化的样本数量
    - create_animations: 是否创建动画(较慢)
    """
    print("="*50)
    print("开始可视化VIL数据")
    print("="*50)
    
    # 读取数据
    print("\n1. 读取数据...")
    data = load_h5_data(h5_file_path)
    
    # 创建VIL配色方案
    print("\n2. 创建VIL配色方案...")
    cmap, norm = create_vil_colormap()
    
    # # 方案1: 所有样本第一帧概览
    # print("\n3. 生成所有样本第一帧概览...")
    # visualize_all_samples_first_frame(
    #     data, cmap, norm,
    #     output_dir / "all_samples_first_frame.png"
    # )
    
    # # 方案2: 时间平均图
    # print("\n4. 生成时间平均图...")
    # visualize_temporal_mean(
    #     data, cmap, norm,
    #     output_dir / "temporal_mean.png"
    # )
    
    # 方案3: 详细可视化指定数量的样本
    print(f"\n5. 详细可视化前{num_samples_to_visualize}个样本...")
    sample_dir = output_dir / "individual_samples"
    sample_dir.mkdir(exist_ok=True)
    
    for i in range(min(num_samples_to_visualize, data.shape[0])):
        visualize_sample_grid(
            data, i, cmap, norm,
            sample_dir / f"sample_{i:04d}_grid.png"
        )
        
        if i % 50 == 0:
            print(f"  已完成 {i}/{num_samples_to_visualize} 个样本")
    
    # 方案4: 创建动画(可选)
    # if create_animations:
    #     print("\n6. 创建样本动画...")
    #     animation_dir = output_dir / "animations"
    #     animation_dir.mkdir(exist_ok=True)
        
    #     for i in range(min(5, data.shape[0])):  # 只创建前5个样本的动画
    #         create_sample_animation(
    #             data, i, cmap, norm,
    #             animation_dir / f"sample_{i:04d}_animation.gif"
    #         )
    
    print("\n" + "="*50)
    print(f"可视化完成! 所有图像已保存到: {output_dir}")
    print("="*50)

if __name__ == "__main__":
    # 配置参数
    H5_FILE_PATH = "/gpfs/home/E23301254/vil/wannan_rain.h5"  # 修改为你的h5文件路径
    NUM_SAMPLES = 1100  # 要详细可视化的样本数量
    CREATE_ANIMATIONS = False  # 是否创建GIF动画(较慢)
    
    # 设置中文字体(避免中文乱码)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 运行主函数
    main(H5_FILE_PATH, NUM_SAMPLES, CREATE_ANIMATIONS)