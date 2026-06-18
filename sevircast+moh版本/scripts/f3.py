# from datetime import datetime, timedelta
# import glob
# import os

# from fire import Fire
# import h5py
# from matplotlib import pyplot as plt
# import numpy as np
# from sklearn.metrics import mean_squared_error, mean_absolute_error

# from ldcast import f2
# from ldcast.visualization import plots


# def read_data_with_future(
#     data_dir="/work/home/zxb_env01/ldcast/data/demo/",
#     h5_filename="radar_data.h5",
#     past_timesteps=6,  # 修改：历史6帧
#     future_timesteps=6,  # 修改：预测6帧
#     sample_index=0
# ):
#     """
#     读取新格式的h5数据，包含过去和未来的数据
#     返回过去数据和对应的真实未来数据
    
#     修改：适配6帧历史 + 6帧未来的任务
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
    
#     # 数据形状应该是 (N, T, 128, 128)，其中T>=12（6历史+6未来）
#     if len(data.shape) != 4:
#         raise ValueError(f"Expected 4D data (N,T,128,128), got shape {data.shape}")
    
#     # 选择一个样本
#     sample_data = data[sample_index]  # 形状: (T, 128, 128)
    
#     # 检查是否有足够的数据
#     total_needed = past_timesteps + future_timesteps  # 12帧
#     if total_needed > sample_data.shape[0]:
#         raise ValueError(f"Need {total_needed} timesteps but only have {sample_data.shape[0]}")
    
#     # 选择数据切片
#     start_idx = sample_data.shape[0] - total_needed
#     R_past = sample_data[start_idx:start_idx + past_timesteps]  # 历史6帧
#     R_future_true = sample_data[start_idx + past_timesteps:start_idx + total_needed]  # 真实未来6帧
    
#     return R_past, R_future_true


# def read_data(
#     data_dir="/home/ustc1958/zxb/shcast/data/demo/",
#     h5_filename="radar_data.h5",
#     past_timesteps=6,  # 修改：历史6帧
#     sample_index=0
# ):
#     """
#     原始的读取数据函数，保持向后兼容
#     """
#     R_past, _ = read_data_with_future(
#         data_dir=data_dir,
#         h5_filename=h5_filename,
#         past_timesteps=past_timesteps,
#         future_timesteps=1,  # 只需要一个未来时间步来保持兼容性
#         sample_index=sample_index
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


# def plot_frame(R, fn, t=None, label=None, vmin=0, vmax=65):
#     """
#     绘制单帧雷达数据
#     """
#     fig = plt.figure(dpi=150, figsize=(8, 6))
#     ax = fig.add_subplot()
    
#     im = ax.imshow(R, cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
#     plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
    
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
    
#     ax.set_title('Radar Reflectivity Data')
#     ax.set_xlabel('X (pixels)')
#     ax.set_ylabel('Y (pixels)')
    
#     fig.savefig(fn, bbox_inches='tight', dpi=150)
#     plt.close(fig)


# def plot_comparison(R_pred, R_true, fn, t=None, vmin=0, vmax=65):
#     """
#     绘制预测值与真实值的对比图
#     """
#     fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    
#     # 预测值
#     im1 = axes[0].imshow(R_pred, cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
#     axes[0].set_title('Predicted')
#     axes[0].set_xlabel('X (pixels)')
#     axes[0].set_ylabel('Y (pixels)')
#     plt.colorbar(im1, ax=axes[0], label='dBZ')
    
#     # 真实值
#     im2 = axes[1].imshow(R_true, cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
#     axes[1].set_title('Ground Truth')
#     axes[1].set_xlabel('X (pixels)')
#     axes[1].set_ylabel('Y (pixels)')
#     plt.colorbar(im2, ax=axes[1], label='dBZ')
    
#     # 差异图
#     diff = R_pred - R_true
#     diff_max = max(abs(diff.min()), abs(diff.max()))
#     im3 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max, origin='lower')
#     axes[2].set_title('Difference (Pred - True)')
#     axes[2].set_xlabel('X (pixels)')
#     axes[2].set_ylabel('Y (pixels)')
#     plt.colorbar(im3, ax=axes[2], label='dBZ')
    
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
#     axes[0, 0].set_ylabel('RMSE (dBZ)')
#     axes[0, 0].grid(True, alpha=0.3)
#     axes[0, 0].set_xticks(range(1, max(timesteps)+1))  # 修改：6个时间步，全部显示
    
#     # MAE
#     axes[0, 1].plot(timesteps, metrics['mae_by_time'], 'r-o', linewidth=2, markersize=4)
#     axes[0, 1].set_title('MAE vs Forecast Time')
#     axes[0, 1].set_xlabel('Forecast Time Step')
#     axes[0, 1].set_ylabel('MAE (dBZ)')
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
    
# RMSE: {metrics['rmse']:.2f} dBZ
# MAE: {metrics['mae']:.2f} dBZ
# Bias: {metrics['bias']:.2f} dBZ
# Correlation: {metrics['correlation']:.3f}

# Time-averaged:
# RMSE: {np.mean(metrics['rmse_by_time']):.2f} dBZ
# MAE: {np.mean(metrics['mae_by_time']):.2f} dBZ
# Correlation: {np.mean(metrics['correlation_by_time']):.3f}

# Data Range: [0, 65] dBZ"""
    
#     axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
#                    fontsize=11, verticalalignment='top',
#                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
#     plt.tight_layout()
#     fn = os.path.join(out_dir, "metrics_summary.png")
#     fig.savefig(fn, bbox_inches='tight', dpi=150)
#     plt.close(fig)
#     print(f"Saved metrics plot: {fn}")


# def create_animation_frames(R_past, R_pred, R_future_true, out_dir, t0, interval, vmin=0, vmax=65):
#     """
#     创建用于制作动画的连续帧图像 - 适配6帧任务
#     """
#     print("Creating animation frames...")
    
#     # 创建动画目录
#     anim_dir = os.path.join(out_dir, "animation")
#     os.makedirs(anim_dir, exist_ok=True)
    
#     # 历史帧（蓝色边框） - 6帧
#     for k in range(R_past.shape[0]):
#         fig = plt.figure(dpi=150, figsize=(8, 6))
#         ax = fig.add_subplot()
        
#         im = ax.imshow(R_past[k,:,:], cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
#         plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
        
#         t = t0 - (R_past.shape[0]-k-1) * interval
#         ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Historical)"),
#                 horizontalalignment='left', verticalalignment='top',
#                 transform=ax.transAxes,
#                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
#         ax.set_title('Radar Reflectivity Data - Historical')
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
        
#         im = ax.imshow(R_pred[k,:,:], cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
#         plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
        
#         t = t0 + (k+1)*interval
#         ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Predicted)"),
#                 horizontalalignment='left', verticalalignment='top',
#                 transform=ax.transAxes,
#                 bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
#         ax.set_title('Radar Reflectivity Data - Predicted')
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
#     ldm_weights_fn="/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch.pt",  # 修改：使用6帧模型权重
#     autoenc_weights_fn="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/vae_6frame_final.pt",  # 修改：使用6帧VAE权重
#     num_diffusion_iters=50,
#     out_dir="/gpfs/home/E23301254/sevircast/figures/demo_6frame/",  # 修改：输出目录添加6frame标识
#     data_dir="/gpfs/home/E23301254/vil/sevir",
#     h5_filename="sevir.h5",
#     t0=datetime(2021,6,22,18,35),
#     interval=timedelta(minutes=5),
#     past_timesteps=6,  # 修改：历史6帧
#     future_timesteps=6,  # 修改：预测6帧
#     sample_index=10463,     #7008, 16353  ,671  20239 ，16313  20231 8549  8558 15955 #shcast 1608
#     #10553 10463  10468   (15955)  (17519)  19520  899  18390)  
#     ensemble_members=1,
#     vmin=0,
#     vmax=65,
#     enable_comparison=True,  # 是否启用对比功能
#     create_animation=True  # 是否创建动画帧
# ):
#     """
#     主要的预测和可视化函数，适配6帧历史+6帧预测的任务
#     数据范围：(0, 65)
#     """
#     print(f"=== 6-Frame Forecast Demo ===")
#     print(f"Historical frames: {past_timesteps}")
#     print(f"Forecast frames: {future_timesteps}")
#     print(f"Data range: [{vmin}, {vmax}]")
#     print(f"Sample index: {sample_index}")
    
#     # 读取数据
#     if enable_comparison:
#         R_past, R_future_true = read_data_with_future(
#             data_dir=data_dir, 
#             h5_filename=h5_filename,
#             past_timesteps=past_timesteps,
#             future_timesteps=future_timesteps,
#             sample_index=sample_index
#         )
#         print(f"Loaded past data shape: {R_past.shape}")
#         print(f"Loaded future true data shape: {R_future_true.shape}")
#     else:
#         R_past = read_data(
#             data_dir=data_dir, 
#             h5_filename=h5_filename,
#             past_timesteps=past_timesteps, 
#             sample_index=sample_index
#         )
#         R_future_true = None
#         print(f"Loaded data shape: {R_past.shape}")
    
#     # 运行预测
#     print("Running forecast...")
#     if ensemble_members == 1:
#         fc = f2.Forecast(
#             ldm_weights_fn=ldm_weights_fn,
#             autoenc_weights_fn=autoenc_weights_fn
#         )
#         R_pred = fc(
#             R_past,
#             num_diffusion_iters=num_diffusion_iters
#         )
#     elif ensemble_members > 1:
#         fc = f2.ForecastDistributed(
#             ldm_weights_fn=ldm_weights_fn,
#             autoenc_weights_fn=autoenc_weights_fn,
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
    
#     # 保存历史数据图像（6帧）
#     print("Saving historical frames...")
#     for k in range(R_past.shape[0]):
#         fn = os.path.join(out_dir, f"R_past-{k:02d}.png")
#         t = t0 - (R_past.shape[0]-k-1) * interval
#         plot_frame(R_past[k,:,:], fn, t=t, label="Historical", vmin=vmin, vmax=vmax)
#         print(f"Saved: {fn}")
    
#     # 保存预测数据图像（6帧）
#     print("Saving predicted frames...")
#     for k in range(R_pred.shape[0]):
#         fn = os.path.join(out_dir, f"R_pred-{k:02d}.png")
#         t = t0 + (k+1)*interval
#         plot_frame(R_pred[k,:,:], fn, t=t, label="Predicted", vmin=vmin, vmax=vmax)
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
#         print(f"RMSE: {metrics['rmse']:.2f} dBZ")
#         print(f"MAE: {metrics['mae']:.2f} dBZ")
#         print(f"Bias: {metrics['bias']:.2f} dBZ")
#         print(f"Correlation: {metrics['correlation']:.3f}")
        
#         # 保存真实值图像
#         print("Saving ground truth frames...")
#         for k in range(R_future_true_comp.shape[0]):
#             fn = os.path.join(out_dir, f"R_true-{k:02d}.png")
#             t = t0 + (k+1)*interval
#             plot_frame(R_future_true_comp[k,:,:], fn, t=t, label="Ground Truth", vmin=vmin, vmax=vmax)
#             print(f"Saved: {fn}")
        
#         # 保存对比图像
#         print("Saving comparison frames...")
#         for k in range(min_timesteps):
#             fn = os.path.join(out_dir, f"R_comparison-{k:02d}.png")
#             t = t0 + (k+1)*interval
#             plot_comparison(R_pred_comp[k,:,:], R_future_true_comp[k,:,:], fn, t=t, vmin=vmin, vmax=vmax)
#             print(f"Saved: {fn}")
        
#         # 保存指标图表
#         plot_metrics_over_time(metrics, out_dir)
        
#         # 保存指标到文件
#         metrics_file = os.path.join(out_dir, "evaluation_metrics.txt")
#         with open(metrics_file, 'w') as f:
#             f.write("=== 6-Frame Forecast Evaluation Metrics ===\n")
#             f.write(f"Data Range: [0, 65] dBZ\n")
#             f.write(f"Historical Frames: {past_timesteps}\n")
#             f.write(f"Forecast Frames: {future_timesteps}\n\n")
#             f.write(f"RMSE: {metrics['rmse']:.4f} dBZ\n")
#             f.write(f"MAE: {metrics['mae']:.4f} dBZ\n")
#             f.write(f"Bias: {metrics['bias']:.4f} dBZ\n")
#             f.write(f"Correlation: {metrics['correlation']:.4f}\n\n")
            
#             f.write("=== Time-step Metrics ===\n")
#             for t, (rmse, mae, corr) in enumerate(zip(
#                 metrics['rmse_by_time'], 
#                 metrics['mae_by_time'], 
#                 metrics['correlation_by_time']
#             )):
#                 f.write(f"Step {t+1:2d}: RMSE={rmse:.3f}, MAE={mae:.3f}, Corr={corr:.3f}\n")
        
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

from datetime import datetime, timedelta
import glob
import os

from fire import Fire
import h5py
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ldcast import f2
from ldcast.visualization import plots


# 新的颜色映射和边界定义
COLOR_MAP = np.array([
    [0, 0, 0, 0],              # 透明 (0-5)
    [0, 236, 236, 255],        # 青色 (5-10)
    [1, 160, 246, 255],        # 亮蓝 (10-15)
    [1, 0, 246, 255],          # 紫色 (15-20)
    [0, 239, 0, 255],          # 亮绿 (20-25)
    [0, 200, 0, 255],          # 绿色 (25-30)
    [0, 144, 0, 255],          # 深绿 (30-35)
    [255, 255, 0, 255],        # 黄色 (35-40)
    [231, 192, 0, 255],        # 浅橙 (40-45)
    [255, 144, 2, 255],        # 橙色 (45-50)
    [255, 0, 0, 255],          # 红色 (50-55)
    [166, 0, 0, 255],          # 深红 (55-60)
    [101, 0, 0, 255],          # 暗红 (60-65)
    [255, 0, 255, 255],        # 粉红 (65-70)
    [153, 85, 201, 255],       # 紫罗兰 (70-75)
    [255, 255, 255, 255]       # 白色 (75+)
]) / 255

# 定义边界值，根据实际情况调整PIXEL_SCALE
PIXEL_SCALE = 80  # 假设的最大值边界，可根据实际数据范围调整
BOUNDS = [0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75, PIXEL_SCALE]


def create_custom_colormap():
    """
    创建基于提供的颜色映射和边界的自定义颜色映射
    """
    # 使用ListedColormap创建离散颜色映射
    custom_cmap = ListedColormap(COLOR_MAP)
    return custom_cmap


def get_norm():
    """创建与颜色映射对应的归一化器"""
    return BoundaryNorm(BOUNDS, ncolors=COLOR_MAP.shape[0], clip=True)


def read_data_with_future(
    data_dir="/work/home/zxb_env01/ldcast/data/demo/",
    h5_filename="radar_data.h5",
    past_timesteps=6,  # 历史6帧
    future_timesteps=6,  # 预测6帧
    sample_index=0
):
    """
    读取新格式的h5数据，包含过去和未来的数据
    返回过去数据和对应的真实未来数据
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
    
    # 数据形状应该是 (N, T, 128, 128)，其中T>=12（6历史+6未来）
    if len(data.shape) != 4:
        raise ValueError(f"Expected 4D data (N,T,128,128), got shape {data.shape}")
    
    # 选择一个样本
    sample_data = data[sample_index]  # 形状: (T, 128, 128)
    
    # 检查是否有足够的数据
    total_needed = past_timesteps + future_timesteps  # 12帧
    if total_needed > sample_data.shape[0]:
        raise ValueError(f"Need {total_needed} timesteps but only have {sample_data.shape[0]}")
    
    # 选择数据切片
    start_idx = sample_data.shape[0] - total_needed
    R_past = sample_data[start_idx:start_idx + past_timesteps]  # 历史6帧
    R_future_true = sample_data[start_idx + past_timesteps:start_idx + total_needed]  # 真实未来6帧
    
    return R_past, R_future_true


def read_data(
    data_dir="/home/ustc1958/zxb/shcast/data/demo/",
    h5_filename="radar_data.h5",
    past_timesteps=6,  # 历史6帧
    sample_index=0
):
    """
    原始的读取数据函数，保持向后兼容
    """
    R_past, _ = read_data_with_future(
        data_dir=data_dir,
        h5_filename=h5_filename,
        past_timesteps=past_timesteps,
        future_timesteps=1,  # 只需要一个未来时间步来保持兼容性
        sample_index=sample_index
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


def plot_frame(R, fn, t=None, label=None, vmin=None, vmax=None):
    """
    绘制单帧雷达数据 - 使用自定义颜色映射
    """
    # 获取自定义颜色映射和归一化器
    custom_cmap = create_custom_colormap()
    norm = get_norm()
    
    fig = plt.figure(dpi=150, figsize=(8, 6))
    ax = fig.add_subplot()
    
    # 使用新的颜色映射和归一化器
    im = ax.imshow(R, cmap=custom_cmap, norm=norm, origin='lower')
    
    # 创建与BOUNDS匹配的colorbar
    cbar = plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
    cbar.set_ticks(BOUNDS[::2])  # 显示间隔的刻度以避免拥挤
    
    if t is not None:
        timestamp = "%Y-%m-%d %H:%M UTC"
        if label is not None:
            timestamp += f" ({label})"
        ax.text(
            0.02, 0.98, t.strftime(timestamp),
            horizontalalignment='left', verticalalignment='top',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )
    
    ax.set_title('Radar Reflectivity Data')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    
    fig.savefig(fn, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_comparison(R_pred, R_true, fn, t=None, vmin=None, vmax=None):
    """
    绘制预测值与真实值的对比图 - 使用自定义颜色映射
    """
    # 获取自定义颜色映射和归一化器
    custom_cmap = create_custom_colormap()
    norm = get_norm()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    
    # 预测值
    im1 = axes[0].imshow(R_pred, cmap=custom_cmap, norm=norm, origin='lower')
    axes[0].set_title('Predicted')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    cbar1 = plt.colorbar(im1, ax=axes[0], label='dBZ')
    cbar1.set_ticks(BOUNDS[::2])
    
    # 真实值
    im2 = axes[1].imshow(R_true, cmap=custom_cmap, norm=norm, origin='lower')
    axes[1].set_title('Ground Truth')
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    cbar2 = plt.colorbar(im2, ax=axes[1], label='dBZ')
    cbar2.set_ticks(BOUNDS[::2])
    
    # 差异图
    diff = R_pred - R_true
    diff_max = max(abs(diff.min()), abs(diff.max()))
    im3 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max, origin='lower')
    axes[2].set_title('Difference (Pred - True)')
    axes[2].set_xlabel('X (pixels)')
    axes[2].set_ylabel('Y (pixels)')
    plt.colorbar(im3, ax=axes[2], label='dBZ')
    
    # 添加时间戳
    if t is not None:
        timestamp = t.strftime("%Y-%m-%d %H:%M UTC")
        fig.suptitle(f'Forecast Comparison - {timestamp}', fontsize=16)
    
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
    axes[0, 0].set_ylabel('RMSE (dBZ)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xticks(range(1, max(timesteps)+1))
    
    # MAE
    axes[0, 1].plot(timesteps, metrics['mae_by_time'], 'r-o', linewidth=2, markersize=4)
    axes[0, 1].set_title('MAE vs Forecast Time')
    axes[0, 1].set_xlabel('Forecast Time Step')
    axes[0, 1].set_ylabel('MAE (dBZ)')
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
    
RMSE: {metrics['rmse']:.2f} dBZ
MAE: {metrics['mae']:.2f} dBZ
Bias: {metrics['bias']:.2f} dBZ
Correlation: {metrics['correlation']:.3f}

Time-averaged:
RMSE: {np.mean(metrics['rmse_by_time']):.2f} dBZ
MAE: {np.mean(metrics['mae_by_time']):.2f} dBZ
Correlation: {np.mean(metrics['correlation_by_time']):.3f}

Data Range: [{BOUNDS[0]}, {BOUNDS[-1]}] dBZ"""
    
    axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
                   fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    fn = os.path.join(out_dir, "metrics_summary.png")
    fig.savefig(fn, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved metrics plot: {fn}")


def create_animation_frames(R_past, R_pred, R_future_true, out_dir, t0, interval, vmin=None, vmax=None):
    """
    创建用于制作动画的连续帧图像 - 适配6帧任务，使用自定义颜色映射
    """
    print("Creating animation frames...")
    
    # 获取自定义颜色映射和归一化器
    custom_cmap = create_custom_colormap()
    norm = get_norm()
    
    # 创建动画目录
    anim_dir = os.path.join(out_dir, "animation")
    os.makedirs(anim_dir, exist_ok=True)
    
    # 历史帧（蓝色边框） - 6帧
    for k in range(R_past.shape[0]):
        fig = plt.figure(dpi=150, figsize=(8, 6))
        ax = fig.add_subplot()
        
        im = ax.imshow(R_past[k,:,:], cmap=custom_cmap, norm=norm, origin='lower')
        cbar = plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
        cbar.set_ticks(BOUNDS[::2])
        
        t = t0 - (R_past.shape[0]-k-1) * interval
        ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Historical)"),
                horizontalalignment='left', verticalalignment='top',
                transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_title('Radar Reflectivity Data - Historical')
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
        
        im = ax.imshow(R_pred[k,:,:], cmap=custom_cmap, norm=norm, origin='lower')
        cbar = plt.colorbar(im, ax=ax, label='Radar Reflectivity (dBZ)')
        cbar.set_ticks(BOUNDS[::2])
        
        t = t0 + (k+1)*interval
        ax.text(0.02, 0.98, t.strftime("%Y-%m-%d %H:%M UTC (Predicted)"),
                horizontalalignment='left', verticalalignment='top',
                transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
        ax.set_title('Radar Reflectivity Data - Predicted')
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
    out_dir="/gpfs/home/E23301254/sevircast/figures/demo_6frame/",
    data_dir="/gpfs/home/E23301254/vil/sevir",
    h5_filename="sevir.h5",
    t0=datetime(2021,6,22,18,35),
    interval=timedelta(minutes=5),
    past_timesteps=6,  # 历史6帧
    future_timesteps=6,  # 预测6帧
    sample_index=18390,
    ensemble_members=1,
    vmin=None,  # 不再使用，由BOUNDS控制
    vmax=None,  # 不再使用，由BOUNDS控制
    enable_comparison=True,
    create_animation=True
):
    """
    主要的预测和可视化函数，适配6帧历史+6帧预测的任务
    数据范围由BOUNDS定义
    """
    print(f"=== 6-Frame Forecast Demo ===")
    print(f"Historical frames: {past_timesteps}")
    print(f"Forecast frames: {future_timesteps}")
    print(f"Data range: [{BOUNDS[0]}, {BOUNDS[-1]}]")
    print(f"Sample index: {sample_index}")
    
    # 读取数据
    if enable_comparison:
        R_past, R_future_true = read_data_with_future(
            data_dir=data_dir, 
            h5_filename=h5_filename,
            past_timesteps=past_timesteps,
            future_timesteps=future_timesteps,
            sample_index=sample_index
        )
        print(f"Loaded past data shape: {R_past.shape}")
        print(f"Loaded future true data shape: {R_future_true.shape}")
    else:
        R_past = read_data(
            data_dir=data_dir, 
            h5_filename=h5_filename,
            past_timesteps=past_timesteps, 
            sample_index=sample_index
        )
        R_future_true = None
        print(f"Loaded data shape: {R_past.shape}")
    
    # 运行预测
    print("Running forecast...")
    if ensemble_members == 1:
        fc = f2.Forecast(
            ldm_weights_fn=ldm_weights_fn,
            autoenc_weights_fn=autoenc_weights_fn
        )
        R_pred = fc(
            R_past,
            num_diffusion_iters=num_diffusion_iters
        )
    elif ensemble_members > 1:
        fc = f2.ForecastDistributed(
            ldm_weights_fn=ldm_weights_fn,
            autoenc_weights_fn=autoenc_weights_fn,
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
    
    # 保存历史数据图像（6帧）
    print("Saving historical frames...")
    for k in range(R_past.shape[0]):
        fn = os.path.join(out_dir, f"R_past-{k:02d}.png")
        t = t0 - (R_past.shape[0]-k-1) * interval
        plot_frame(R_past[k,:,:], fn, t=t, label="Historical")
        print(f"Saved: {fn}")
    
    # 保存预测数据图像（6帧）
    print("Saving predicted frames...")
    for k in range(R_pred.shape[0]):
        fn = os.path.join(out_dir, f"R_pred-{k:02d}.png")
        t = t0 + (k+1)*interval
        plot_frame(R_pred[k,:,:], fn, t=t, label="Predicted")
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
        print(f"RMSE: {metrics['rmse']:.2f} dBZ")
        print(f"MAE: {metrics['mae']:.2f} dBZ")
        print(f"Bias: {metrics['bias']:.2f} dBZ")
        print(f"Correlation: {metrics['correlation']:.3f}")
        
        # 保存真实值图像
        print("Saving ground truth frames...")
        for k in range(R_future_true_comp.shape[0]):
            fn = os.path.join(out_dir, f"R_true-{k:02d}.png")
            t = t0 + (k+1)*interval
            plot_frame(R_future_true_comp[k,:,:], fn, t=t, label="Ground Truth")
            print(f"Saved: {fn}")
        
        # 保存对比图像
        print("Saving comparison frames...")
        for k in range(min_timesteps):
            fn = os.path.join(out_dir, f"R_comparison-{k:02d}.png")
            t = t0 + (k+1)*interval
            plot_comparison(R_pred_comp[k,:,:], R_future_true_comp[k,:,:], fn, t=t)
            print(f"Saved: {fn}")
        
        # 保存指标图表
        plot_metrics_over_time(metrics, out_dir)
        
        # 保存指标到文件
        metrics_file = os.path.join(out_dir, "evaluation_metrics.txt")
        with open(metrics_file, 'w') as f:
            f.write("=== 6-Frame Forecast Evaluation Metrics ===\n")
            f.write(f"Data Range: [{BOUNDS[0]}, {BOUNDS[-1]}] dBZ\n")
            f.write(f"Historical Frames: {past_timesteps}\n")
            f.write(f"Forecast Frames: {future_timesteps}\n\n")
            f.write(f"RMSE: {metrics['rmse']:.4f} dBZ\n")
            f.write(f"MAE: {metrics['mae']:.4f} dBZ\n")
            f.write(f"Bias: {metrics['bias']:.4f} dBZ\n")
            f.write(f"Correlation: {metrics['correlation']:.4f}\n\n")
            
            f.write("=== Time-step Metrics ===\n")
            for t, (rmse, mae, corr) in enumerate(zip(
                metrics['rmse_by_time'], 
                metrics['mae_by_time'], 
                metrics['correlation_by_time']
            )):
                f.write(f"Step {t+1:2d}: RMSE={rmse:.3f}, MAE={mae:.3f}, Corr={corr:.3f}\n")
        
        print(f"Saved metrics to: {metrics_file}")
        
        # 创建动画帧（如果启用）
        if create_animation:
            create_animation_frames(R_past, R_pred, R_future_true_comp, out_dir, t0, interval)
        
        return R_past, R_pred, R_future_true, metrics
    
    # 如果没有启用对比，也可以创建预测动画
    if create_animation and not enable_comparison:
        create_animation_frames(R_past, R_pred, None, out_dir, t0, interval)
    
    print(f"All frames saved to: {out_dir}")
    return R_past, R_pred


if __name__ == "__main__":
    Fire({
        'forecast_demo': forecast_demo,
    })