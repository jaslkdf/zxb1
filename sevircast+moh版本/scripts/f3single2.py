from datetime import datetime, timedelta
import glob
import os

from fire import Fire
import h5py
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ldcast import f2
from ldcast.visualization import plots

# VIL配色方案和级别
VIL_COLORS = [[0.271, 0.271, 0.271],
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


def create_vil_colormap():
    """
    创建VIL配色方案
    """
    # 归一化颜色级别到[0, 1]
    norm_levels = np.array(VIL_LEVELS) / 255.0
    
    # 创建自定义colormap
    vil_cmap = LinearSegmentedColormap.from_list(
        'vil', 
        list(zip(norm_levels, VIL_COLORS)),
        N=256
    )
    
    # 创建BoundaryNorm用于离散化显示
    vil_norm = BoundaryNorm(VIL_LEVELS, vil_cmap.N)
    
    return vil_cmap, vil_norm


def read_data_with_future(
    data_dir="/gpfs/home/E23301254/vil/sevir",
    h5_filename="11.h5",
    past_timesteps=6,  # 历史6帧
    future_timesteps=6,  # 预测6帧
    sample_index=2320,  # 第2321个样本（索引从0开始，所以是2320）
    start_frame=1  # 起始帧索引（0-based，1表示第2帧）
):
    """
    读取新格式的h5数据，适配(2324*128*128*25)格式
    从指定样本的第start_frame+1帧开始选择12帧，前6帧作为历史，后6帧作为未来真实值
    
    Args:
        data_dir: 数据目录
        h5_filename: h5文件名
        past_timesteps: 历史时间步数 (6)
        future_timesteps: 未来时间步数 (6) 
        sample_index: 样本索引 (2320表示第2321个样本)
        start_frame: 起始帧索引 (1表示从第2帧开始)
    
    Returns:
        R_past: 历史6帧数据 (6, 128, 128)
        R_future_true: 未来6帧真实数据 (6, 128, 128)
    """
    fn = os.path.join(data_dir, h5_filename)
    
    if not os.path.exists(fn):
        raise FileNotFoundError(f"Unable to find data file {fn}.")
    
    with h5py.File(fn, 'r') as f:
        if 'data' in f:
            data = f['data'][:]
        else:
            key = list(f.keys())[0]
            data = f[key][:]
    
    print(f"Original data shape: {data.shape}")
    
    # 检查数据格式
    if len(data.shape) != 4:
        raise ValueError(f"Expected 4D data (N,H,W,T), got shape {data.shape}")
    
    if data.shape[0] <= sample_index:
        raise ValueError(f"Sample index {sample_index} exceeds data size {data.shape[0]}")
    
    # 选择第sample_index个样本
    sample_data = data[sample_index]  # 形状: (128, 128, 25)
    
    print(f"Selected sample {sample_index+1} data shape: {sample_data.shape}")
    
    # 转换为 (T, H, W) 格式
    sample_data = np.transpose(sample_data, (2, 0, 1))  # (25, 128, 128)
    print(f"Transposed sample data shape: {sample_data.shape}")
    
    # 检查是否有足够的数据
    total_needed = past_timesteps + future_timesteps  # 12帧
    end_frame = start_frame + total_needed  # 结束帧
    
    if end_frame > sample_data.shape[0]:
        raise ValueError(f"Need {total_needed} timesteps starting from frame {start_frame+1}, but only have {sample_data.shape[0]} total frames")
    
    # 选择指定的12帧：从第start_frame帧开始的12帧
    selected_sequence = sample_data[start_frame:end_frame]  # 选择第2-13帧（索引1-12）
    
    print(f"Selected sequence shape: {selected_sequence.shape}")
    print(f"Using frames {start_frame+1} to {end_frame} (1-indexed): frames {start_frame+1}-{start_frame+past_timesteps} as history, frames {start_frame+past_timesteps+1}-{end_frame} as future")
    
    # 分割为历史帧和未来帧
    R_past = selected_sequence[:past_timesteps]  # 前6帧作为历史（第2-7帧）
    R_future_true = selected_sequence[past_timesteps:past_timesteps + future_timesteps]  # 后6帧作为未来真实值（第8-13帧）
    
    print(f"Historical frames shape: {R_past.shape}")
    print(f"Future true frames shape: {R_future_true.shape}")
    print(f"Data range - Past: [{R_past.min():.2f}, {R_past.max():.2f}]")
    print(f"Data range - Future: [{R_future_true.min():.2f}, {R_future_true.max():.2f}]")
    
    return R_past, R_future_true


def read_data(
    data_dir="/gpfs/home/E23301254/vil/sevir",
    h5_filename="11.h5",
    past_timesteps=6,
    sample_index=2320,
    start_frame=1  # 新增参数
):
    """
    原始的读取数据函数，保持向后兼容
    """
    R_past, _ = read_data_with_future(
        data_dir=data_dir,
        h5_filename=h5_filename,
        past_timesteps=past_timesteps,
        future_timesteps=1,  # 只需要一个未来时间步来保持兼容性
        sample_index=sample_index,
        start_frame=start_frame  # 传递起始帧参数
    )
    return R_past


def calculate_metrics(pred, true, mask=None):
    """
    计算预测评估指标
    
    Args:
        pred: 预测值 (T, H, W)
        true: 真实值 (T, H, W)
        mask: 掩码，用于忽略某些区域 (H, W) 或 None
    
    Returns:
        dict: 包含各种评估指标的字典
    """
    if mask is not None:
        # 应用掩码
        pred_masked = pred[:, mask]
        true_masked = true[:, mask]
    else:
        pred_masked = pred.flatten()
        true_masked = true.flatten()
    
    metrics = {}
    
    # 基本指标
    metrics['rmse'] = np.sqrt(mean_squared_error(true_masked, pred_masked))
    metrics['mae'] = mean_absolute_error(true_masked, pred_masked)
    metrics['bias'] = np.mean(pred_masked - true_masked)
    
    # 相关系数
    if len(pred_masked) > 1:
        metrics['correlation'] = np.corrcoef(pred_masked, true_masked)[0, 1]
    else:
        metrics['correlation'] = np.nan
    
    # 按时间步的指标
    metrics['rmse_by_time'] = []
    metrics['mae_by_time'] = []
    metrics['correlation_by_time'] = []
    
    for t in range(pred.shape[0]):
        if mask is not None:
            p_t = pred[t][mask]
            r_t = true[t][mask]
        else:
            p_t = pred[t].flatten()
            r_t = true[t].flatten()
        
        metrics['rmse_by_time'].append(np.sqrt(mean_squared_error(r_t, p_t)))
        metrics['mae_by_time'].append(mean_absolute_error(r_t, p_t))
        
        if len(p_t) > 1:
            corr = np.corrcoef(p_t, r_t)[0, 1]
            metrics['correlation_by_time'].append(corr if not np.isnan(corr) else 0)
        else:
            metrics['correlation_by_time'].append(0)
    
    return metrics


def plot_frame(R, fn, t=None, label=None, vmin=0, vmax=255):
    """
    绘制单帧VIL数据 - 使用专业VIL配色方案，不显示任何文字标签
    """
    # 创建VIL配色方案
    vil_cmap, vil_norm = create_vil_colormap()
    
    fig = plt.figure(dpi=150, figsize=(8, 6))
    ax = fig.add_subplot()
    
    # 移除origin='lower'参数，使用默认的'upper'
    im = ax.imshow(R, cmap=vil_cmap, norm=vil_norm)
    cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
    cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
    # 完全移除所有文字标签显示
    # 不显示时间、标签或任何文字信息
    
    ax.set_title('VIL Data')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    
    fig.savefig(fn, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_comparison(R_pred, R_true, fn, t=None, vmin=0, vmax=255):
    """
    绘制预测值与真实值的对比图 - 使用VIL配色方案，不显示时间
    """
    # 创建VIL配色方案
    vil_cmap, vil_norm = create_vil_colormap()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    
    # 预测值 - 移除origin='lower'
    im1 = axes[0].imshow(R_pred, cmap=vil_cmap, norm=vil_norm)
    axes[0].set_title('Predicted')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    cbar1 = plt.colorbar(im1, ax=axes[0], label='VIL Intensity', ticks=VIL_LEVELS)
    cbar1.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
    # 真实值 - 移除origin='lower'
    im2 = axes[1].imshow(R_true, cmap=vil_cmap, norm=vil_norm)
    axes[1].set_title('Ground Truth')
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    cbar2 = plt.colorbar(im2, ax=axes[1], label='VIL Intensity', ticks=VIL_LEVELS)
    cbar2.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
    # 差异图 - 移除origin='lower'
    diff = R_pred - R_true
    diff_max = max(abs(diff.min()), abs(diff.max()))
    im3 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max)
    axes[2].set_title('Difference (Pred - True)')
    axes[2].set_xlabel('X (pixels)')
    axes[2].set_ylabel('Y (pixels)')
    plt.colorbar(im3, ax=axes[2], label='VIL Intensity Difference')
    
    # 移除时间戳显示
    # if t is not None:
    #     timestamp = t.strftime("%Y-%m-%d %H:%M UTC")
    #     fig.suptitle(f'Forecast Comparison - {timestamp}', fontsize=16)
    
    # 只显示基本标题
    fig.suptitle('Forecast Comparison', fontsize=16)
    
    plt.tight_layout()
    fig.savefig(fn, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_metrics_over_time(metrics, out_dir):
    """
    绘制评估指标随时间变化的图表
    """
    timesteps = range(1, len(metrics['rmse_by_time']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    
    # RMSE
    axes[0, 0].plot(timesteps, metrics['rmse_by_time'], 'b-o', linewidth=2, markersize=4)
    axes[0, 0].set_title('RMSE vs Forecast Time')
    axes[0, 0].set_xlabel('Forecast Time Step')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xticks(range(1, max(timesteps)+1))
    
    # MAE
    axes[0, 1].plot(timesteps, metrics['mae_by_time'], 'r-o', linewidth=2, markersize=4)
    axes[0, 1].set_title('MAE vs Forecast Time')
    axes[0, 1].set_xlabel('Forecast Time Step')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xticks(range(1, max(timesteps)+1))
    
    # Correlation
    axes[1, 0].plot(timesteps, metrics['correlation_by_time'], 'g-o', linewidth=2, markersize=4)
    axes[1, 0].set_title('Correlation vs Forecast Time')
    axes[1, 0].set_xlabel('Forecast Time Step')
    axes[1, 0].set_ylabel('Correlation Coefficient')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_xticks(range(1, max(timesteps)+1))
    
    # 总结统计
    axes[1, 1].axis('off')
    summary_text = f"""Overall Statistics (6-frame forecast):
    
RMSE: {metrics['rmse']:.2f}
MAE: {metrics['mae']:.2f}
Bias: {metrics['bias']:.2f}
Correlation: {metrics['correlation']:.3f}

Time-averaged:
RMSE: {np.mean(metrics['rmse_by_time']):.2f}
MAE: {np.mean(metrics['mae_by_time']):.2f}
Correlation: {np.mean(metrics['correlation_by_time']):.3f}

Data Range: [0, 255] VIL Intensity"""
    
    axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
                   fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    fn = os.path.join(out_dir, "metrics_summary.png")
    fig.savefig(fn, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved metrics plot: {fn}")


def create_animation_frames(R_past, R_pred, R_future_true, out_dir, t0, interval, vmin=0, vmax=255):
    """
    创建用于制作动画的连续帧图像 - 使用VIL配色方案，不显示任何文字标签
    """
    print("Creating animation frames...")
    
    # 创建VIL配色方案
    vil_cmap, vil_norm = create_vil_colormap()
    
    # 创建动画目录
    anim_dir = os.path.join(out_dir, "animation")
    os.makedirs(anim_dir, exist_ok=True)
    
    # 历史帧（蓝色边框） - 6帧
    for k in range(R_past.shape[0]):
        fig = plt.figure(dpi=150, figsize=(8, 6))
        ax = fig.add_subplot()
        
        # 移除origin='lower'
        im = ax.imshow(R_past[k,:,:], cmap=vil_cmap, norm=vil_norm)
        cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
        cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
        
        # 完全移除文字标签显示
        # 不显示任何文字信息
        
        ax.set_title('VIL Data - Historical')
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        
        # 蓝色边框表示历史数据
        for spine in ax.spines.values():
            spine.set_edgecolor('blue')
            spine.set_linewidth(4)
        
        fn = os.path.join(anim_dir, f"frame_{k:03d}_historical.png")
        fig.savefig(fn, bbox_inches='tight', dpi=150)
        plt.close(fig)
    
    # 预测帧（红色边框） - 6帧
    for k in range(R_pred.shape[0]):
        fig = plt.figure(dpi=150, figsize=(8, 6))
        ax = fig.add_subplot()
        
        # 移除origin='lower'
        im = ax.imshow(R_pred[k,:,:], cmap=vil_cmap, norm=vil_norm)
        cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
        cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
        
        # 完全移除文字标签显示
        # 不显示任何文字信息
        
        ax.set_title('VIL Data - Predicted')
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        
        # 红色边框表示预测数据
        for spine in ax.spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(4)
        
        fn = os.path.join(anim_dir, f"frame_{R_past.shape[0]+k:03d}_predicted.png")
        fig.savefig(fn, bbox_inches='tight', dpi=150)
        plt.close(fig)
    
    print(f"Animation frames saved to: {anim_dir}")
    return anim_dir


def forecast_demo(
    ldm_weights_fn="/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch.pt",
    autoenc_weights_fn="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/vae_6frame_final.pt",
    num_diffusion_iters=50,
    out_dir="/gpfs/home/E23301254/sevircast/figures/demo_6frame_sample2321_frames2to13/",
    data_dir="/gpfs/home/E23301254/vil/sevir",
    h5_filename="11.h5",
    t0=datetime(2021,6,22,18,35),
    interval=timedelta(minutes=5),
    past_timesteps=6,  # 历史6帧
    future_timesteps=6,  # 预测6帧
    sample_index=228,  # 第1468个样本（索引从0开始）
    start_frame=0,  # 新增参数：起始帧索引（1表示从第2帧开始）
    ensemble_members=1,
    vmin=0,
    vmax=255,  # 修改为255，适配新数据范围
    enable_comparison=True,
    create_animation=True
):
    """
    主要的预测和可视化函数
    专门处理(2324*128*128*25)格式的数据
    选择指定样本的第2到第13帧进行6帧历史+6帧预测
    """
    print(f"=== 6-Frame Forecast Demo for Sample {sample_index+1} (Frames 2-13) ===")
    print(f"Historical frames: {past_timesteps} (frames {start_frame+1}-{start_frame+past_timesteps})")
    print(f"Forecast frames: {future_timesteps} (frames {start_frame+past_timesteps+1}-{start_frame+past_timesteps+future_timesteps})")
    print(f"Data range: [{vmin}, {vmax}]")
    print(f"Sample index: {sample_index+1} (第{sample_index+1}个样本)")
    print(f"Using frames 2-13 of the selected sample")
    
    # 读取数据
    if enable_comparison:
        R_past, R_future_true = read_data_with_future(
            data_dir=data_dir, 
            h5_filename=h5_filename,
            past_timesteps=past_timesteps,
            future_timesteps=future_timesteps,
            sample_index=sample_index,
            start_frame=start_frame  # 传递起始帧参数
        )
        print(f"Loaded past data shape: {R_past.shape}")
        print(f"Loaded future true data shape: {R_future_true.shape}")
    else:
        R_past = read_data(
            data_dir=data_dir, 
            h5_filename=h5_filename,
            past_timesteps=past_timesteps, 
            sample_index=sample_index,
            start_frame=start_frame  # 传递起始帧参数
        )
        R_future_true = None
        print(f"Loaded data shape: {R_past.shape}")
    
    # 运行预测
    print("Running forecast...")
    if ensemble_members == 1:
        fc = f2.Forecast(
            ldm_weights_fn=ldm_weights_fn,
            autoenc_weights_fn=autoenc_weights_fn,
            data_range=(0, 255)  # 添加数据范围参数
        )
        R_pred = fc(
            R_past,
            num_diffusion_iters=num_diffusion_iters
        )
    elif ensemble_members > 1:
        fc = f2.ForecastDistributed(
            ldm_weights_fn=ldm_weights_fn,
            autoenc_weights_fn=autoenc_weights_fn,
            data_range=(0, 255)  # 添加数据范围参数
        )
        R_past_batch = R_past.reshape((1,) + R_past.shape)
        R_pred = fc(
            R_past_batch,
            num_diffusion_iters=num_diffusion_iters,
            ensemble_members=ensemble_members    
        )
        R_pred = R_pred[0,...].mean(axis=-1)  # 计算集合平均
    else:
        raise ValueError("ensemble_members must be > 0")

    print(f"Prediction shape: {R_pred.shape}")

    # 创建输出目录
    os.makedirs(out_dir, exist_ok=True)
    
    # 保存历史数据图像（6帧：第2-7帧）
    print("Saving historical frames...")
    for k in range(R_past.shape[0]):
        fn = os.path.join(out_dir, f"R_past-frame{start_frame+1+k:02d}-{k:02d}.png")
        t = t0 - (R_past.shape[0]-k-1) * interval
        plot_frame(R_past[k,:,:], fn, t=t, label=f"Historical (Frame {start_frame+1+k})", vmin=vmin, vmax=vmax)
        print(f"Saved: {fn}")
    
    # 保存预测数据图像（6帧：第8-13帧对应的预测）
    print("Saving predicted frames...")
    for k in range(R_pred.shape[0]):
        fn = os.path.join(out_dir, f"R_pred-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
        t = t0 + (k+1)*interval
        plot_frame(R_pred[k,:,:], fn, t=t, label=f"Predicted (Frame {start_frame+past_timesteps+1+k})", vmin=vmin, vmax=vmax)
        print(f"Saved: {fn}")
    
    # 对比分析（如果启用）
    if enable_comparison and R_future_true is not None:
        print("Performing comparison analysis...")
        
        # 确保预测和真实数据的时间步数匹配
        min_timesteps = min(R_pred.shape[0], R_future_true.shape[0])
        R_pred_comp = R_pred[:min_timesteps]
        R_future_true_comp = R_future_true[:min_timesteps]
        
        # 计算评估指标
        metrics = calculate_metrics(R_pred_comp, R_future_true_comp)
        
        # 打印总体指标
        print("\n=== 6-Frame Forecast Evaluation Metrics ===")
        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"MAE: {metrics['mae']:.2f}")
        print(f"Bias: {metrics['bias']:.2f}")
        print(f"Correlation: {metrics['correlation']:.3f}")
        
        # 保存真实值图像（第8-13帧）
        print("Saving ground truth frames...")
        for k in range(R_future_true_comp.shape[0]):
            fn = os.path.join(out_dir, f"R_true-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
            t = t0 + (k+1)*interval
            plot_frame(R_future_true_comp[k,:,:], fn, t=t, label=f"Ground Truth (Frame {start_frame+past_timesteps+1+k})", vmin=vmin, vmax=vmax)
            print(f"Saved: {fn}")
        
        # 保存对比图像
        print("Saving comparison frames...")
        for k in range(min_timesteps):
            fn = os.path.join(out_dir, f"R_comparison-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
            t = t0 + (k+1)*interval
            plot_comparison(R_pred_comp[k,:,:], R_future_true_comp[k,:,:], fn, t=t, vmin=vmin, vmax=vmax)
            print(f"Saved: {fn}")
        
        # 保存指标图表
        plot_metrics_over_time(metrics, out_dir)
        
        # 保存指标到文件
        metrics_file = os.path.join(out_dir, "evaluation_metrics.txt")
        with open(metrics_file, 'w') as f:
            f.write("=== 6-Frame Forecast Evaluation Metrics ===\n")
            f.write(f"Sample: {sample_index+1} (第{sample_index+1}个样本)\n")
            f.write(f"Data Range: [0, 255] VIL Intensity\n")
            f.write(f"Historical Frames: {past_timesteps} (frames {start_frame+1}-{start_frame+past_timesteps})\n")
            f.write(f"Forecast Frames: {future_timesteps} (frames {start_frame+past_timesteps+1}-{start_frame+past_timesteps+future_timesteps})\n\n")
            f.write(f"RMSE: {metrics['rmse']:.4f}\n")
            f.write(f"MAE: {metrics['mae']:.4f}\n")
            f.write(f"Bias: {metrics['bias']:.4f}\n")
            f.write(f"Correlation: {metrics['correlation']:.4f}\n\n")
            
            f.write("=== Time-step Metrics ===\n")
            for t, (rmse, mae, corr) in enumerate(zip(
                metrics['rmse_by_time'], 
                metrics['mae_by_time'], 
                metrics['correlation_by_time']
            )):
                frame_num = start_frame + past_timesteps + 1 + t
                f.write(f"Frame {frame_num:2d} (Step {t+1:2d}): RMSE={rmse:.3f}, MAE={mae:.3f}, Corr={corr:.3f}\n")
        
        print(f"Saved metrics to: {metrics_file}")
        
        # 创建动画帧（如果启用）
        if create_animation:
            create_animation_frames(R_past, R_pred, R_future_true_comp, out_dir, t0, interval, vmin, vmax)
        
        return R_past, R_pred, R_future_true, metrics
    
    # 如果没有启用对比，也可以创建预测动画
    if create_animation and not enable_comparison:
        create_animation_frames(R_past, R_pred, None, out_dir, t0, interval, vmin, vmax)
    
    print(f"All frames saved to: {out_dir}")
    return R_past, R_pred


if __name__ == "__main__":
    Fire({
        'forecast_demo': forecast_demo,
    })
# from datetime import datetime, timedelta
# import glob
# import os

# from fire import Fire
# import h5py
# from matplotlib import pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
# import numpy as np
# from sklearn.metrics import mean_squared_error, mean_absolute_error

# from ldcast import f2
# from ldcast.visualization import plots

# # VIL配色方案和级别
# VIL_COLORS = [[0.262, 0.262, 0.262],
#  [0.30196078431372547, 0.30196078431372547, 0.30196078431372547],
# [0.1568627450980392, 0.7450980392156863, 0.1568627450980392],
# [0.09803921568627451, 0.5882352941176471, 0.09803921568627451],
# [0.0392156862745098, 0.4117647058823529, 0.0392156862745098],
# [0.0392156862745098, 0.29411764705882354, 0.0392156862745098],
# [0.9607843137254902, 0.9607843137254902, 0.0],
# [0.9294117647058824, 0.6745098039215687, 0.0],
# [0.9411764705882353, 0.43137254901960786, 0.0],
# [0.6274509803921569, 0.0, 0.0],
# [0.9058823529411765, 0.0, 1.0]]

# VIL_LEVELS = [0.0, 16.0, 31.0, 59.0, 74.0, 100.0, 133.0, 160.0, 181.0, 219.0, 255.0]


# def create_vil_colormap():
#     """
#     创建VIL配色方案
#     """
#     # 归一化颜色级别到[0, 1]
#     norm_levels = np.array(VIL_LEVELS) / 255.0
    
#     # 创建自定义colormap
#     vil_cmap = LinearSegmentedColormap.from_list(
#         'vil', 
#         list(zip(norm_levels, VIL_COLORS)),
#         N=256
#     )
    
#     # 创建BoundaryNorm用于离散化显示
#     vil_norm = BoundaryNorm(VIL_LEVELS, vil_cmap.N)
    
#     return vil_cmap, vil_norm


# def read_data_with_future(
#     data_dir="/gpfs/home/E23301254/vil/sevir",
#     h5_filename="11.h5",
#     past_timesteps=6,  # 历史6帧
#     future_timesteps=6,  # 预测6帧
#     sample_index=2320,  # 第2321个样本（索引从0开始，所以是2320）
#     start_frame=1  # 起始帧索引（0-based，1表示第2帧）
# ):
#     """
#     读取新格式的h5数据，适配(2324*128*128*25)格式
#     从指定样本的第start_frame+1帧开始选择12帧，前6帧作为历史，后6帧作为未来真实值
    
#     Args:
#         data_dir: 数据目录
#         h5_filename: h5文件名
#         past_timesteps: 历史时间步数 (6)
#         future_timesteps: 未来时间步数 (6) 
#         sample_index: 样本索引 (2320表示第2321个样本)
#         start_frame: 起始帧索引 (1表示从第2帧开始)
    
#     Returns:
#         R_past: 历史6帧数据 (6, 128, 128)
#         R_future_true: 未来6帧真实数据 (6, 128, 128)
#     """
#     fn = os.path.join(data_dir, h5_filename)
    
#     if not os.path.exists(fn):
#         raise FileNotFoundError(f"Unable to find data file {fn}.")
    
#     with h5py.File(fn, 'r') as f:
#         if 'data' in f:
#             data = f['data'][:]
#         else:
#             key = list(f.keys())[0]
#             data = f[key][:]
    
#     print(f"Original data shape: {data.shape}")
    
#     # 检查数据格式
#     if len(data.shape) != 4:
#         raise ValueError(f"Expected 4D data (N,H,W,T), got shape {data.shape}")
    
#     if data.shape[0] <= sample_index:
#         raise ValueError(f"Sample index {sample_index} exceeds data size {data.shape[0]}")
    
#     # 选择第sample_index个样本
#     sample_data = data[sample_index]  # 形状: (128, 128, 25)
    
#     print(f"Selected sample {sample_index+1} data shape: {sample_data.shape}")
    
#     # 转换为 (T, H, W) 格式
#     sample_data = np.transpose(sample_data, (2, 0, 1))  # (25, 128, 128)
#     print(f"Transposed sample data shape: {sample_data.shape}")
    
#     # 检查是否有足够的数据
#     total_needed = past_timesteps + future_timesteps  # 12帧
#     end_frame = start_frame + total_needed  # 结束帧
    
#     if end_frame > sample_data.shape[0]:
#         raise ValueError(f"Need {total_needed} timesteps starting from frame {start_frame+1}, but only have {sample_data.shape[0]} total frames")
    
#     # 选择指定的12帧：从第start_frame帧开始的12帧
#     selected_sequence = sample_data[start_frame:end_frame]  # 选择第2-13帧（索引1-12）
    
#     print(f"Selected sequence shape: {selected_sequence.shape}")
#     print(f"Using frames {start_frame+1} to {end_frame} (1-indexed): frames {start_frame+1}-{start_frame+past_timesteps} as history, frames {start_frame+past_timesteps+1}-{end_frame} as future")
    
#     # 分割为历史帧和未来帧
#     R_past = selected_sequence[:past_timesteps]  # 前6帧作为历史（第2-7帧）
#     R_future_true = selected_sequence[past_timesteps:past_timesteps + future_timesteps]  # 后6帧作为未来真实值（第8-13帧）
    
#     print(f"Historical frames shape: {R_past.shape}")
#     print(f"Future true frames shape: {R_future_true.shape}")
#     print(f"Data range - Past: [{R_past.min():.2f}, {R_past.max():.2f}]")
#     print(f"Data range - Future: [{R_future_true.min():.2f}, {R_future_true.max():.2f}]")
    
#     return R_past, R_future_true


# def read_data(
#     data_dir="/gpfs/home/E23301254/vil/sevir",
#     h5_filename="11.h5",
#     past_timesteps=6,
#     sample_index=2320,
#     start_frame=1  # 新增参数
# ):
#     """
#     原始的读取数据函数，保持向后兼容
#     """
#     R_past, _ = read_data_with_future(
#         data_dir=data_dir,
#         h5_filename=h5_filename,
#         past_timesteps=past_timesteps,
#         future_timesteps=1,  # 只需要一个未来时间步来保持兼容性
#         sample_index=sample_index,
#         start_frame=start_frame  # 传递起始帧参数
#     )
#     return R_past


# def calculate_metrics(pred, true, mask=None):
#     """
#     计算预测评估指标
    
#     Args:
#         pred: 预测值 (T, H, W)
#         true: 真实值 (T, H, W)
#         mask: 掩码，用于忽略某些区域 (H, W) 或 None
    
#     Returns:
#         dict: 包含各种评估指标的字典
#     """
#     if mask is not None:
#         # 应用掩码
#         pred_masked = pred[:, mask]
#         true_masked = true[:, mask]
#     else:
#         pred_masked = pred.flatten()
#         true_masked = true.flatten()
    
#     metrics = {}
    
#     # 基本指标
#     metrics['rmse'] = np.sqrt(mean_squared_error(true_masked, pred_masked))
#     metrics['mae'] = mean_absolute_error(true_masked, pred_masked)
#     metrics['bias'] = np.mean(pred_masked - true_masked)
    
#     # 相关系数
#     if len(pred_masked) > 1:
#         metrics['correlation'] = np.corrcoef(pred_masked, true_masked)[0, 1]
#     else:
#         metrics['correlation'] = np.nan
    
#     # 按时间步的指标
#     metrics['rmse_by_time'] = []
#     metrics['mae_by_time'] = []
#     metrics['correlation_by_time'] = []
    
#     for t in range(pred.shape[0]):
#         if mask is not None:
#             p_t = pred[t][mask]
#             r_t = true[t][mask]
#         else:
#             p_t = pred[t].flatten()
#             r_t = true[t].flatten()
        
#         metrics['rmse_by_time'].append(np.sqrt(mean_squared_error(r_t, p_t)))
#         metrics['mae_by_time'].append(mean_absolute_error(r_t, p_t))
        
#         if len(p_t) > 1:
#             corr = np.corrcoef(p_t, r_t)[0, 1]
#             metrics['correlation_by_time'].append(corr if not np.isnan(corr) else 0)
#         else:
#             metrics['correlation_by_time'].append(0)
    
#     return metrics


# def plot_frame(R, fn, t=None, label=None, vmin=0, vmax=255):
#     """
#     绘制单帧VIL数据 - 使用专业VIL配色方案
#     """
#     # 创建VIL配色方案
#     vil_cmap, vil_norm = create_vil_colormap()
    
#     fig = plt.figure(dpi=150, figsize=(8, 6))
#     ax = fig.add_subplot()
    
#     # 移除origin='lower'参数，使用默认的'upper'
#     im = ax.imshow(R, cmap=vil_cmap, norm=vil_norm)
#     cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
#     cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
#     if t is not None:
#         timestamp = "%Y-%m-%d %H:%M UTC"
#         if label is not None:
#             timestamp += f" ({label})"
#         ax.text(
#             0.02, 0.98, t.strftime(timestamp),
#             horizontalalignment='left', verticalalignment='top',
#             transform=ax.transAxes,
#             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
#         )
    
#     ax.set_title('VIL Data')
#     ax.set_xlabel('X (pixels)')
#     ax.set_ylabel('Y (pixels)')
    
#     fig.savefig(fn, bbox_inches='tight', dpi=150)
#     plt.close(fig)


# def plot_comparison(R_pred, R_true, fn, t=None, vmin=0, vmax=255):
#     """
#     绘制预测值与真实值的对比图 - 使用VIL配色方案
#     """
#     # 创建VIL配色方案
#     vil_cmap, vil_norm = create_vil_colormap()
    
#     fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    
#     # 预测值 - 移除origin='lower'
#     im1 = axes[0].imshow(R_pred, cmap=vil_cmap, norm=vil_norm)
#     axes[0].set_title('Predicted')
#     axes[0].set_xlabel('X (pixels)')
#     axes[0].set_ylabel('Y (pixels)')
#     cbar1 = plt.colorbar(im1, ax=axes[0], label='VIL Intensity', ticks=VIL_LEVELS)
#     cbar1.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
#     # 真实值 - 移除origin='lower'
#     im2 = axes[1].imshow(R_true, cmap=vil_cmap, norm=vil_norm)
#     axes[1].set_title('Ground Truth')
#     axes[1].set_xlabel('X (pixels)')
#     axes[1].set_ylabel('Y (pixels)')
#     cbar2 = plt.colorbar(im2, ax=axes[1], label='VIL Intensity', ticks=VIL_LEVELS)
#     cbar2.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
    
#     # 差异图 - 移除origin='lower'
#     diff = R_pred - R_true
#     diff_max = max(abs(diff.min()), abs(diff.max()))
#     im3 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max)
#     axes[2].set_title('Difference (Pred - True)')
#     axes[2].set_xlabel('X (pixels)')
#     axes[2].set_ylabel('Y (pixels)')
#     plt.colorbar(im3, ax=axes[2], label='VIL Intensity Difference')
    
#     # 添加时间戳
#     if t is not None:
#         timestamp = t.strftime("%Y-%m-%d %H:%M UTC")
#         fig.suptitle(f'Forecast Comparison - {timestamp}', fontsize=16)
    
#     plt.tight_layout()
#     fig.savefig(fn, bbox_inches='tight', dpi=150)
#     plt.close(fig)


# def plot_metrics_over_time(metrics, out_dir):
#     """
#     绘制评估指标随时间变化的图表
#     """
#     timesteps = range(1, len(metrics['rmse_by_time']) + 1)
    
#     fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    
#     # RMSE
#     axes[0, 0].plot(timesteps, metrics['rmse_by_time'], 'b-o', linewidth=2, markersize=4)
#     axes[0, 0].set_title('RMSE vs Forecast Time')
#     axes[0, 0].set_xlabel('Forecast Time Step')
#     axes[0, 0].set_ylabel('RMSE')
#     axes[0, 0].grid(True, alpha=0.3)
#     axes[0, 0].set_xticks(range(1, max(timesteps)+1))
    
#     # MAE
#     axes[0, 1].plot(timesteps, metrics['mae_by_time'], 'r-o', linewidth=2, markersize=4)
#     axes[0, 1].set_title('MAE vs Forecast Time')
#     axes[0, 1].set_xlabel('Forecast Time Step')
#     axes[0, 1].set_ylabel('MAE')
#     axes[0, 1].grid(True, alpha=0.3)
#     axes[0, 1].set_xticks(range(1, max(timesteps)+1))
    
#     # Correlation
#     axes[1, 0].plot(timesteps, metrics['correlation_by_time'], 'g-o', linewidth=2, markersize=4)
#     axes[1, 0].set_title('Correlation vs Forecast Time')
#     axes[1, 0].set_xlabel('Forecast Time Step')
#     axes[1, 0].set_ylabel('Correlation Coefficient')
#     axes[1, 0].grid(True, alpha=0.3)
#     axes[1, 0].set_ylim(0, 1)
#     axes[1, 0].set_xticks(range(1, max(timesteps)+1))
    
#     # 总结统计
#     axes[1, 1].axis('off')
#     summary_text = f"""Overall Statistics (6-frame forecast):
    
# RMSE: {metrics['rmse']:.2f}
# MAE: {metrics['mae']:.2f}
# Bias: {metrics['bias']:.2f}
# Correlation: {metrics['correlation']:.3f}

# Time-averaged:
# RMSE: {np.mean(metrics['rmse_by_time']):.2f}
# MAE: {np.mean(metrics['mae_by_time']):.2f}
# Correlation: {np.mean(metrics['correlation_by_time']):.3f}

# Data Range: [0, 255] VIL Intensity"""
    
#     axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
#                    fontsize=11, verticalalignment='top',
#                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
#     plt.tight_layout()
#     fn = os.path.join(out_dir, "metrics_summary.png")
#     fig.savefig(fn, bbox_inches='tight', dpi=150)
#     plt.close(fig)
#     print(f"Saved metrics plot: {fn}")


# def create_animation_frames(R_past, R_pred, R_future_true, out_dir, t0, interval, vmin=0, vmax=255):
#     """
#     创建用于制作动画的连续帧图像 - 使用VIL配色方案
#     """
#     print("Creating animation frames...")
    
#     # 创建VIL配色方案
#     vil_cmap, vil_norm = create_vil_colormap()
    
#     # 创建动画目录
#     anim_dir = os.path.join(out_dir, "animation")
#     os.makedirs(anim_dir, exist_ok=True)
    
#     # 历史帧（蓝色边框） - 6帧
#     for k in range(R_past.shape[0]):
#         fig = plt.figure(dpi=150, figsize=(8, 6))
#         ax = fig.add_subplot()
        
#         # 移除origin='lower'
#         im = ax.imshow(R_past[k,:,:], cmap=vil_cmap, norm=vil_norm)
#         cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
#         cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
        
#         t = t0 - (R_past.shape[0]-k-1) * interval
#         ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Historical)"),
#                 horizontalalignment='left', verticalalignment='top',
#                 transform=ax.transAxes,
#                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
#         ax.set_title('VIL Data - Historical')
#         ax.set_xlabel('X (pixels)')
#         ax.set_ylabel('Y (pixels)')
        
#         # 蓝色边框表示历史数据
#         for spine in ax.spines.values():
#             spine.set_edgecolor('blue')
#             spine.set_linewidth(4)
        
#         fn = os.path.join(anim_dir, f"frame_{k:03d}_historical.png")
#         fig.savefig(fn, bbox_inches='tight', dpi=150)
#         plt.close(fig)
    
#     # 预测帧（红色边框） - 6帧
#     for k in range(R_pred.shape[0]):
#         fig = plt.figure(dpi=150, figsize=(8, 6))
#         ax = fig.add_subplot()
        
#         # 移除origin='lower'
#         im = ax.imshow(R_pred[k,:,:], cmap=vil_cmap, norm=vil_norm)
#         cbar = plt.colorbar(im, ax=ax, label='VIL Intensity', ticks=VIL_LEVELS)
#         cbar.ax.set_yticklabels([f'{int(v)}' for v in VIL_LEVELS])
        
#         t = t0 + (k+1)*interval
#         ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Predicted)"),
#                 horizontalalignment='left', verticalalignment='top',
#                 transform=ax.transAxes,
#                 bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
#         ax.set_title('VIL Data - Predicted')
#         ax.set_xlabel('X (pixels)')
#         ax.set_ylabel('Y (pixels)')
        
#         # 红色边框表示预测数据
#         for spine in ax.spines.values():
#             spine.set_edgecolor('red')
#             spine.set_linewidth(4)
        
#         fn = os.path.join(anim_dir, f"frame_{R_past.shape[0]+k:03d}_predicted.png")
#         fig.savefig(fn, bbox_inches='tight', dpi=150)
#         plt.close(fig)
    
#     print(f"Animation frames saved to: {anim_dir}")
#     return anim_dir


# def forecast_demo(
#     ldm_weights_fn="/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch.pt",
#     autoenc_weights_fn="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/vae_6frame_final.pt",
#     num_diffusion_iters=50,
#     out_dir="/gpfs/home/E23301254/sevircast/figures/demo_6frame_sample2321_frames2to13/",
#     data_dir="/gpfs/home/E23301254/vil/sevir",
#     h5_filename="11.h5",
#     t0=datetime(2021,6,22,18,35),
#     interval=timedelta(minutes=5),
#     past_timesteps=6,  # 历史6帧
#     future_timesteps=6,  # 预测6帧
#     sample_index=1468,  # 第2321个样本（索引从0开始）
#     start_frame=7,  # 新增参数：起始帧索引（1表示从第2帧开始）
#     ensemble_members=1,
#     vmin=0,
#     vmax=255,  # 修改为255，适配新数据范围
#     enable_comparison=True,
#     create_animation=True
# ):
#     """
#     主要的预测和可视化函数
#     专门处理(2324*128*128*25)格式的数据
#     选择指定样本的第2到第13帧进行6帧历史+6帧预测
#     """
#     print(f"=== 6-Frame Forecast Demo for Sample {sample_index+1} (Frames 2-13) ===")
#     print(f"Historical frames: {past_timesteps} (frames {start_frame+1}-{start_frame+past_timesteps})")
#     print(f"Forecast frames: {future_timesteps} (frames {start_frame+past_timesteps+1}-{start_frame+past_timesteps+future_timesteps})")
#     print(f"Data range: [{vmin}, {vmax}]")
#     print(f"Sample index: {sample_index+1} (第{sample_index+1}个样本)")
#     print(f"Using frames 2-13 of the selected sample")
    
#     # 读取数据
#     if enable_comparison:
#         R_past, R_future_true = read_data_with_future(
#             data_dir=data_dir, 
#             h5_filename=h5_filename,
#             past_timesteps=past_timesteps,
#             future_timesteps=future_timesteps,
#             sample_index=sample_index,
#             start_frame=start_frame  # 传递起始帧参数
#         )
#         print(f"Loaded past data shape: {R_past.shape}")
#         print(f"Loaded future true data shape: {R_future_true.shape}")
#     else:
#         R_past = read_data(
#             data_dir=data_dir, 
#             h5_filename=h5_filename,
#             past_timesteps=past_timesteps, 
#             sample_index=sample_index,
#             start_frame=start_frame  # 传递起始帧参数
#         )
#         R_future_true = None
#         print(f"Loaded data shape: {R_past.shape}")
    
#     # 运行预测
#     print("Running forecast...")
#     if ensemble_members == 1:
#         fc = f2.Forecast(
#             ldm_weights_fn=ldm_weights_fn,
#             autoenc_weights_fn=autoenc_weights_fn,
#             data_range=(0, 255)  # 添加数据范围参数
#         )
#         R_pred = fc(
#             R_past,
#             num_diffusion_iters=num_diffusion_iters
#         )
#     elif ensemble_members > 1:
#         fc = f2.ForecastDistributed(
#             ldm_weights_fn=ldm_weights_fn,
#             autoenc_weights_fn=autoenc_weights_fn,
#             data_range=(0, 255)  # 添加数据范围参数
#         )
#         R_past_batch = R_past.reshape((1,) + R_past.shape)
#         R_pred = fc(
#             R_past_batch,
#             num_diffusion_iters=num_diffusion_iters,
#             ensemble_members=ensemble_members    
#         )
#         R_pred = R_pred[0,...].mean(axis=-1)  # 计算集合平均
#     else:
#         raise ValueError("ensemble_members must be > 0")

#     print(f"Prediction shape: {R_pred.shape}")

#     # 创建输出目录
#     os.makedirs(out_dir, exist_ok=True)
    
#     # 保存历史数据图像（6帧：第2-7帧）
#     print("Saving historical frames...")
#     for k in range(R_past.shape[0]):
#         fn = os.path.join(out_dir, f"R_past-frame{start_frame+1+k:02d}-{k:02d}.png")
#         t = t0 - (R_past.shape[0]-k-1) * interval
#         plot_frame(R_past[k,:,:], fn, t=t, label=f"Historical (Frame {start_frame+1+k})", vmin=vmin, vmax=vmax)
#         print(f"Saved: {fn}")
    
#     # 保存预测数据图像（6帧：第8-13帧对应的预测）
#     print("Saving predicted frames...")
#     for k in range(R_pred.shape[0]):
#         fn = os.path.join(out_dir, f"R_pred-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
#         t = t0 + (k+1)*interval
#         plot_frame(R_pred[k,:,:], fn, t=t, label=f"Predicted (Frame {start_frame+past_timesteps+1+k})", vmin=vmin, vmax=vmax)
#         print(f"Saved: {fn}")
    
#     # 对比分析（如果启用）
#     if enable_comparison and R_future_true is not None:
#         print("Performing comparison analysis...")
        
#         # 确保预测和真实数据的时间步数匹配
#         min_timesteps = min(R_pred.shape[0], R_future_true.shape[0])
#         R_pred_comp = R_pred[:min_timesteps]
#         R_future_true_comp = R_future_true[:min_timesteps]
        
#         # 计算评估指标
#         metrics = calculate_metrics(R_pred_comp, R_future_true_comp)
        
#         # 打印总体指标
#         print("\n=== 6-Frame Forecast Evaluation Metrics ===")
#         print(f"RMSE: {metrics['rmse']:.2f}")
#         print(f"MAE: {metrics['mae']:.2f}")
#         print(f"Bias: {metrics['bias']:.2f}")
#         print(f"Correlation: {metrics['correlation']:.3f}")
        
#         # 保存真实值图像（第8-13帧）
#         print("Saving ground truth frames...")
#         for k in range(R_future_true_comp.shape[0]):
#             fn = os.path.join(out_dir, f"R_true-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
#             t = t0 + (k+1)*interval
#             plot_frame(R_future_true_comp[k,:,:], fn, t=t, label=f"Ground Truth (Frame {start_frame+past_timesteps+1+k})", vmin=vmin, vmax=vmax)
#             print(f"Saved: {fn}")
        
#         # 保存对比图像
#         print("Saving comparison frames...")
#         for k in range(min_timesteps):
#             fn = os.path.join(out_dir, f"R_comparison-frame{start_frame+past_timesteps+1+k:02d}-{k:02d}.png")
#             t = t0 + (k+1)*interval
#             plot_comparison(R_pred_comp[k,:,:], R_future_true_comp[k,:,:], fn, t=t, vmin=vmin, vmax=vmax)
#             print(f"Saved: {fn}")
        
#         # 保存指标图表
#         plot_metrics_over_time(metrics, out_dir)
        
#         # 保存指标到文件
#         metrics_file = os.path.join(out_dir, "evaluation_metrics.txt")
#         with open(metrics_file, 'w') as f:
#             f.write("=== 6-Frame Forecast Evaluation Metrics ===\n")
#             f.write(f"Sample: {sample_index+1} (第{sample_index+1}个样本)\n")
#             f.write(f"Data Range: [0, 255] VIL Intensity\n")
#             f.write(f"Historical Frames: {past_timesteps} (frames {start_frame+1}-{start_frame+past_timesteps})\n")
#             f.write(f"Forecast Frames: {future_timesteps} (frames {start_frame+past_timesteps+1}-{start_frame+past_timesteps+future_timesteps})\n\n")
#             f.write(f"RMSE: {metrics['rmse']:.4f}\n")
#             f.write(f"MAE: {metrics['mae']:.4f}\n")
#             f.write(f"Bias: {metrics['bias']:.4f}\n")
#             f.write(f"Correlation: {metrics['correlation']:.4f}\n\n")
            
#             f.write("=== Time-step Metrics ===\n")
#             for t, (rmse, mae, corr) in enumerate(zip(
#                 metrics['rmse_by_time'], 
#                 metrics['mae_by_time'], 
#                 metrics['correlation_by_time']
#             )):
#                 frame_num = start_frame + past_timesteps + 1 + t
#                 f.write(f"Frame {frame_num:2d} (Step {t+1:2d}): RMSE={rmse:.3f}, MAE={mae:.3f}, Corr={corr:.3f}\n")
        
#         print(f"Saved metrics to: {metrics_file}")
        
#         # 创建动画帧（如果启用）
#         if create_animation:
#             create_animation_frames(R_past, R_pred, R_future_true_comp, out_dir, t0, interval, vmin, vmax)
        
#         return R_past, R_pred, R_future_true, metrics
    
#     # 如果没有启用对比，也可以创建预测动画
#     if create_animation and not enable_comparison:
#         create_animation_frames(R_past, R_pred, None, out_dir, t0, interval, vmin, vmax)
    
#     print(f"All frames saved to: {out_dir}")
#     return R_past, R_pred


# if __name__ == "__main__":
#     Fire({
#         'forecast_demo': forecast_demo,
#     })