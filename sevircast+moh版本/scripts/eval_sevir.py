import os
import gc
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import h5py
from sklearn.model_selection import train_test_split
from scipy import linalg
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import re
from typing import Optional, Sequence
from einops import rearrange
from torchmetrics import Metric

# 导入您的模块
from ldcast import f2
from train_nowcaster2 import RadarDataset, RadarDataModule, normalize_radar_data


def _threshold(target, pred, T):
    """
    Returns binary tensors t,p the same shape as target & pred.  t = 1 wherever
    target > t.  p =1 wherever pred > t.  p and t are set to 0 wherever EITHER
    t or p are nan.
    This is useful for counts that don't involve correct rejections.

    Parameters
    ----------
    target
        torch.Tensor
    pred
        torch.Tensor
    T
        numeric_type:   threshold
    Returns
    -------
    t
    p
    """
    t = (target >= T).float()
    p = (pred >= T).float()
    is_nan = torch.logical_or(torch.isnan(target),
                              torch.isnan(pred))
    t[is_nan] = 0
    p[is_nan] = 0
    return t, p


def _calc_hits_misses_fas(t, p):
    hits = torch.sum(t * p)
    misses = torch.sum(t * (1 - p))
    fas = torch.sum((1 - t) * p)
    return hits, misses, fas


class SEVIRSkillScore(Metric):
    r"""
    The calculation of skill scores in SEVIR challenge is slightly different:
        `mCSI = sum(mCSI_t) / T`
    See https://github.com/MIT-AI-Accelerator/sevir_challenges/blob/dev/radar_nowcasting/RadarNowcastBenchmarks.ipynb for more details.
    """
    full_state_update: bool = True

    def __init__(self,
                 layout: str = "NHWT",
                 mode: str = "0",
                 seq_len: Optional[int] = None,
                 preprocess_type: str = "sevir",
                 threshold_list: Sequence[int] = (16, 74, 133, 160, 181, 219),
                 metrics_list: Sequence[str] = ("csi", "bias", "sucr", "pod"),
                 eps: float = 1e-4,
                 ):
        r"""
        Parameters
        ----------
        seq_len
        layout
        mode:   str
            Should be in ("0", "1", "2")
            "0":
                cumulates hits/misses/fas of all test pixels
                score_avg takes average over all thresholds
                return
                    score_thresh shape = (1, )
                    score_avg shape = (1, )
            "1":
                cumulates hits/misses/fas of each step
                score_avg takes average over all thresholds while keeps the seq_len dim
                return
                    score_thresh shape = (seq_len, )
                    score_avg shape = (seq_len, )
            "2":
                cumulates hits/misses/fas of each step
                score_avg takes average over all thresholds, then takes average over the seq_len dim
                return
                    score_thresh shape = (1, )
                    score_avg shape = (1, )
        preprocess_type：    str
            valid values are "sevir", f"sevir_pool{x}", where `x` is the pool scale factor
        threshold_list
        """
        super().__init__()
        self.layout = layout
        self.parse_layout()
        assert preprocess_type == "sevir" or preprocess_type.startswith("sevir_pool")
        self.preprocess_type = preprocess_type
        self.threshold_list = threshold_list
        self.metrics_list = metrics_list
        self.eps = eps
        self.mode = mode
        self.seq_len = seq_len

        self.pred_probs = None
        self.actuals = None
        
        if mode in ("0", ):
            self.keep_seq_len_dim = False
            state_shape = (len(self.threshold_list), )
        elif mode in ("1", "2"):
            self.keep_seq_len_dim = True
            assert isinstance(self.seq_len, int), "seq_len must be provided when we need to keep seq_len dim."
            state_shape = (len(self.threshold_list), self.seq_len)
        else:
            raise NotImplementedError(f"mode {mode} not supported!")

        self.add_state("hits",
                       default=torch.zeros(state_shape),
                       dist_reduce_fx="sum")
        self.add_state("misses",
                       default=torch.zeros(state_shape),
                       dist_reduce_fx="sum")
        self.add_state("fas",
                       default=torch.zeros(state_shape),
                       dist_reduce_fx="sum")

    @property
    def hits_misses_fas_reduce_dims(self):
        if not hasattr(self, "_hits_misses_fas_reduce_dims"):
            seq_dim = self.layout.find('T')
            self._hits_misses_fas_reduce_dims = list(range(len(self.layout)))
            if self.keep_seq_len_dim:
                self._hits_misses_fas_reduce_dims.pop(seq_dim)
        return self._hits_misses_fas_reduce_dims

    def parse_layout(self):
        self.batch_axis = self.layout.find("N")
        self.einops_layout = " ".join(self.layout)

    @staticmethod
    def pod(hits, misses, fas, eps):
        return hits / (hits + misses + eps)

    @staticmethod
    def sucr(hits, misses, fas, eps):
        return hits / (hits + fas + eps)

    @staticmethod
    def csi(hits, misses, fas, eps):
        return hits / (hits + misses + fas + eps)

    @staticmethod
    def bias(hits, misses, fas, eps):
        bias = (hits + fas) / (hits + misses + eps)
        logbias = torch.pow(bias / torch.log(torch.tensor(2.0)), 2.0)
        return logbias

    def calc_seq_hits_misses_fas(self, pred, target, threshold):
        """
        Parameters
        ----------
        pred, target:   torch.Tensor
        threshold:  int

        Returns
        -------
        hits, misses, fas:  torch.Tensor
            each has shape (seq_len, )
        """
        with torch.no_grad():
            t, p = _threshold(target, pred, threshold)
            hits = torch.sum(t * p, dim=self.hits_misses_fas_reduce_dims).int()
            misses = torch.sum(t * (1 - p), dim=self.hits_misses_fas_reduce_dims).int()
            fas = torch.sum((1 - t) * p, dim=self.hits_misses_fas_reduce_dims).int()
        return hits, misses, fas

    def preprocess(self, pred, target):
        # 简化预处理，因为我们的数据已经是正确格式
        if self.preprocess_type == "sevir":
            return pred, target
        elif self.preprocess_type.startswith("sevir_pool"):
            self.pool_scale = int(re.search(r'\d+', self.preprocess_type).group())
            batch_size = target.shape[0]
            
            # 修复einops重排列问题
            # 输入: (N, T, H, W) -> (N*T, H, W)
            pred = rearrange(pred, "N T H W -> (N T) H W")
            target = rearrange(target, "N T H W -> (N T) H W")
            
            # 添加通道维度用于池化: (N*T, H, W) -> (N*T, 1, H, W)
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
            
            # 应用最大池化
            pred = F.max_pool2d(pred, kernel_size=self.pool_scale, stride=self.pool_scale)
            target = F.max_pool2d(target, kernel_size=self.pool_scale, stride=self.pool_scale)
            
            # 移除通道维度: (N*T, 1, H//pool, W//pool) -> (N*T, H//pool, W//pool)
            pred = pred.squeeze(1)
            target = target.squeeze(1)
            
            # 重新排列回原始格式: (N*T, H//pool, W//pool) -> (N, T, H//pool, W//pool)
            pred = rearrange(pred, "(N T) H W -> N T H W", N=batch_size)
            target = rearrange(target, "(N T) H W -> N T H W", N=batch_size)
        else:
            raise NotImplementedError
        return pred, target

    def update(self, pred: torch.Tensor, target: torch.Tensor, elapsed_time: Optional[float] = None):
        pred, target = self.preprocess(pred, target)
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas = self.calc_seq_hits_misses_fas(pred, target, threshold)
            self.hits[i] += hits
            self.misses[i] += misses
            self.fas[i] += fas
        if elapsed_time is not None:
            batch_size = pred.shape[self.batch_axis]
            self.total_time += torch.tensor(elapsed_time)
            self.total_samples += batch_size

    def compute(self):
        metrics_dict = {
            'pod': self.pod,
            'csi': self.csi,
            'sucr': self.sucr,
            'bias': self.bias}
        ret = {}
        for threshold in self.threshold_list:
            ret[threshold] = {}
        ret["avg"] = {}
        for metrics in self.metrics_list:
            if self.keep_seq_len_dim:
                score_avg = np.zeros((self.seq_len, ))
            else:
                score_avg = 0
            # shape = (len(threshold_list), seq_len) if self.keep_seq_len_dim,
            # else shape = (len(threshold_list),)
            scores = metrics_dict[metrics](self.hits, self.misses, self.fas, self.eps)
            scores = scores.detach().cpu().numpy()
            for i, threshold in enumerate(self.threshold_list):
                if self.keep_seq_len_dim:
                    score = scores[i]  # shape = (seq_len, )
                else:
                    score = scores[i].item()  # shape = (1, )
                if self.mode in ("0", "1"):
                    ret[threshold][metrics] = score
                elif self.mode in ("2", ):
                    ret[threshold][metrics] = np.mean(score).item()
                else:
                    raise NotImplementedError
                score_avg += score
            score_avg /= len(self.threshold_list)
            if self.mode in ("0", "1"):
                ret["avg"][metrics] = score_avg
            elif self.mode in ("2",):
                ret["avg"][metrics] = np.mean(score_avg).item()
            else:
                raise NotImplementedError
        return ret


class VideoEvaluationMetrics:
    """视频评估指标计算类"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
    def extract_features_for_fvd(self, video_tensor):
        """
        提取用于FVD计算的特征
        这里使用简化的3D特征提取，实际应用中可能需要使用预训练的3D CNN
        """
        # 确保是tensor
        if not isinstance(video_tensor, torch.Tensor):
            video_tensor = torch.tensor(video_tensor, dtype=torch.float32)
        
        video_tensor = video_tensor.to(self.device)
        
        # 调整维度
        if len(video_tensor.shape) == 3:
            video_tensor = video_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, T, H, W)
        elif len(video_tensor.shape) == 4:
            video_tensor = video_tensor.unsqueeze(1)  # (B, 1, T, H, W)
        
        # 3D平均池化
        pooled = F.avg_pool3d(video_tensor, kernel_size=(2, 4, 4), stride=(1, 4, 4))
        
        # 展平并计算统计特征
        features = pooled.view(pooled.shape[0], -1)
        
        # 添加统计特征
        mean_feat = torch.mean(video_tensor.view(video_tensor.shape[0], -1), dim=1, keepdim=True)
        std_feat = torch.std(video_tensor.view(video_tensor.shape[0], -1), dim=1, keepdim=True)
        
        features = torch.cat([features, mean_feat, std_feat], dim=1)
        
        return features
    
    def compute_fvd(self, pred_videos, true_videos, batch_size=16):
        """
        计算Fréchet Video Distance (FVD)
        """
        def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
            """计算两个多元高斯分布的Fréchet距离"""
            mu1 = np.atleast_1d(mu1)
            mu2 = np.atleast_1d(mu2)
            
            sigma1 = np.atleast_2d(sigma1)
            sigma2 = np.atleast_2d(sigma2)
            
            diff = mu1 - mu2
            
            # 计算平方根乘积
            covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
            if not np.isfinite(covmean).all():
                msg = ('fid calculation produces singular product; '
                       'adding %s to diagonal of cov estimates') % eps
                print(msg)
                offset = np.eye(sigma1.shape[0]) * eps
                covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
            
            # 数值稳定性检查
            if np.iscomplexobj(covmean):
                if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                    m = np.max(np.abs(covmean.imag))
                    raise ValueError('Imaginary component {}'.format(m))
                covmean = covmean.real
            
            tr_covmean = np.trace(covmean)
            
            return (diff.dot(diff) + np.trace(sigma1) + 
                   np.trace(sigma2) - 2 * tr_covmean)
        
        # 将数据转换为tensor
        if not isinstance(pred_videos, torch.Tensor):
            pred_videos = torch.tensor(pred_videos, dtype=torch.float32)
        if not isinstance(true_videos, torch.Tensor):
            true_videos = torch.tensor(true_videos, dtype=torch.float32)
        
        # 提取特征
        pred_features_list = []
        true_features_list = []
        
        # 分批处理以节省内存
        for i in range(0, len(pred_videos), batch_size):
            pred_batch = pred_videos[i:i+batch_size]
            true_batch = true_videos[i:i+batch_size]
            
            with torch.no_grad():
                pred_feat = self.extract_features_for_fvd(pred_batch)
                true_feat = self.extract_features_for_fvd(true_batch)
                
            pred_features_list.append(pred_feat.cpu())
            true_features_list.append(true_feat.cpu())
        
        # 合并特征
        pred_features = torch.cat(pred_features_list, dim=0).numpy()
        true_features = torch.cat(true_features_list, dim=0).numpy()
        
        # 计算统计量
        mu_pred = np.mean(pred_features, axis=0)
        sigma_pred = np.cov(pred_features, rowvar=False)
        
        mu_true = np.mean(true_features, axis=0)
        sigma_true = np.cov(true_features, rowvar=False)
        
        # 计算FVD
        fvd = calculate_frechet_distance(mu_pred, sigma_pred, mu_true, sigma_true)
        
        return fvd
    
    def compute_crps(self, pred, true):
        """
        计算Continuous Ranked Probability Score (CRPS)
        对于确定性预测，CRPS等于MAE
        """
        # 确保数据格式正确
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()
        if isinstance(true, torch.Tensor):
            true = true.cpu().numpy()
            
        pred = np.array(pred, dtype=np.float32)
        true = np.array(true, dtype=np.float32)
        
        # 计算绝对误差（对于确定性预测，CRPS = MAE）
        crps = np.mean(np.abs(pred - true))
        
        return crps


def load_test_data(data_path, batch_size=8):
    """加载测试数据"""
    print("Loading test data...")
    
    # 创建数据模块
    datamodule = RadarDataModule(
        data_path=data_path,
        batch_size=batch_size,
        input_frames=6,
        output_frames=6
    )
    
    # 准备和设置数据
    datamodule.prepare_data()
    datamodule.setup()
    
    return datamodule.test_dataloader()


def run_evaluation(
    ldm_weights_fn="/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch.pt",
    autoenc_weights_fn="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/vae_6frame_final.pt",
    data_path="/gpfs/home/E23301254/vil/sevir/sevir.h5",
    output_dir="/gpfs/home/E23301254/sevircast/evaluation_results/",
    num_diffusion_iters=50,
    max_samples=100,  # 限制测试样本数量以节省时间
    batch_size=8,
    device='auto'
):
    """
    运行完整的评估流程
    """
    print("=== 6-Frame Forecast Evaluation ===")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化评估指标计算器
    eval_device = 'cuda' if (device == 'auto' and torch.cuda.is_available()) else device
    
    # 初始化SEVIR标准评估指标
    sevir_metrics = SEVIRSkillScore(
        layout="NTHW",  # 批次, 时间, 高度, 宽度
        mode="0",  # 累积所有测试像素
        preprocess_type="sevir",  # 不使用池化
        threshold_list=(16, 74, 133, 160, 181, 219),
        metrics_list=("csi", "bias", "sucr", "pod"),
        eps=1e-4
    )
    
    # 池化版本的SEVIR评估指标
    sevir_metrics_pool4 = SEVIRSkillScore(
        layout="NTHW",
        mode="0",
        preprocess_type="sevir_pool4",  # 4x池化
        threshold_list=(16, 74, 133, 160, 181, 219),
        metrics_list=("csi", "bias", "sucr", "pod"),
        eps=1e-4
    )
    
    sevir_metrics_pool16 = SEVIRSkillScore(
        layout="NTHW",
        mode="0",
        preprocess_type="sevir_pool16",  # 16x池化
        threshold_list=(16, 74, 133, 160, 181, 219),
        metrics_list=("csi", "bias", "sucr", "pod"),
        eps=1e-4
    )
    
    # 额外的评估指标计算器
    video_metrics = VideoEvaluationMetrics(device=eval_device)
    
    # 初始化预测模型
    print("Initializing forecast model...")
    fc = f2.Forecast(
        ldm_weights_fn=ldm_weights_fn,
        autoenc_weights_fn=autoenc_weights_fn,
        gpu=device,
        data_range=(0, 255),
        verbose=True
    )
    
    # 加载测试数据
    test_loader = load_test_data(data_path, batch_size)
    
    # 存储预测结果和真实值
    all_predictions = []
    all_ground_truth = []
    
    print(f"Running predictions on test set (max {max_samples} samples)...")
    
    sample_count = 0
    with torch.no_grad():
        for batch_idx, (input_data, target_data) in enumerate(tqdm(test_loader)):
            if sample_count >= max_samples:
                break
                
            # 处理批次数据
            batch_size_actual = input_data.shape[0]
            
            for i in range(batch_size_actual):
                if sample_count >= max_samples:
                    break
                
                # 获取单个样本
                input_sample = input_data[i, 0].numpy()  # (6, 128, 128)
                target_sample = target_data[i, 0].numpy()  # (6, 128, 128)
                
                # 反归一化到(0, 255)范围
                input_sample = (input_sample + 1.0) / 2.0 * 255.0
                input_sample = np.clip(input_sample, 0, 255)
                
                target_sample = (target_sample + 1.0) / 2.0 * 255.0
                target_sample = np.clip(target_sample, 0, 255)
                
                # 运行预测
                try:
                    pred_sample = fc(
                        input_sample,
                        num_diffusion_iters=num_diffusion_iters
                    )
                    
                    # 确保预测结果在正确范围内
                    pred_sample = np.clip(pred_sample, 0, 255)
                    
                    all_predictions.append(pred_sample)
                    all_ground_truth.append(target_sample)
                    
                    sample_count += 1
                    
                    if sample_count % 10 == 0:
                        print(f"Processed {sample_count}/{max_samples} samples")
                        
                except Exception as e:
                    print(f"Error processing sample {sample_count}: {e}")
                    continue
            
            # 清理GPU内存
            if eval_device == 'cuda':
                torch.cuda.empty_cache()
            gc.collect()
    
    print(f"Completed predictions for {len(all_predictions)} samples")
    
    # 转换为numpy数组
    all_predictions = np.array(all_predictions)  # (N, 6, 128, 128)
    all_ground_truth = np.array(all_ground_truth)  # (N, 6, 128, 128)
    
    print(f"Prediction array shape: {all_predictions.shape}")
    print(f"Ground truth array shape: {all_ground_truth.shape}")
    print(f"Prediction range: [{all_predictions.min():.2f}, {all_predictions.max():.2f}]")
    print(f"Ground truth range: [{all_ground_truth.min():.2f}, {all_ground_truth.max():.2f}]")
    
    # 计算SEVIR标准评估指标
    print("\nComputing SEVIR evaluation metrics...")
    
    # 转换数据格式为SEVIR评估所需的格式 (N, T, H, W)
    pred_tensor = torch.tensor(all_predictions, dtype=torch.float32)  # (N, T, H, W)
    true_tensor = torch.tensor(all_ground_truth, dtype=torch.float32)  # (N, T, H, W)
    
    # 更新SEVIR评估指标
    sevir_metrics.update(pred_tensor, true_tensor)
    sevir_metrics_pool4.update(pred_tensor, true_tensor)
    sevir_metrics_pool16.update(pred_tensor, true_tensor)
    
    # 计算结果
    sevir_results = sevir_metrics.compute()
    sevir_results_pool4 = sevir_metrics_pool4.compute()
    sevir_results_pool16 = sevir_metrics_pool16.compute()
    
    # 计算额外指标
    print("Computing additional metrics...")
    
    # 计算CRPS
    crps_scores = []
    for i in range(len(all_predictions)):
        crps = video_metrics.compute_crps(all_predictions[i], all_ground_truth[i])
        crps_scores.append(crps)
    avg_crps = np.mean(crps_scores)
    
    # 计算FVD
    print("Computing FVD...")
    try:
        fvd = video_metrics.compute_fvd(all_predictions, all_ground_truth, batch_size=16)
    except Exception as e:
        print(f"Error computing FVD: {e}")
        fvd = np.nan
    
    # 整理最终结果
    final_results = {
        'SEVIR_Standard': sevir_results,
        'SEVIR_Pool4': sevir_results_pool4,
        'SEVIR_Pool16': sevir_results_pool16,
        'Additional_Metrics': {
            'CRPS': avg_crps,
            'FVD': fvd
        },
        'Sample_Info': {
            'num_samples': len(all_predictions),
            'data_shape': all_predictions.shape,
            'prediction_range': [float(all_predictions.min()), float(all_predictions.max())],
            'ground_truth_range': [float(all_ground_truth.min()), float(all_ground_truth.max())]
        }
    }
    
    # 打印结果
    print("\n=== Final Evaluation Results ===")
    print(f"Evaluated on {len(all_predictions)} samples")
    print(f"Thresholds: {sevir_metrics.threshold_list}")
    print()
    
    print("SEVIR Standard Metrics:")
    for metric in sevir_results["avg"].keys():
        print(f"  {metric.upper()}: {sevir_results['avg'][metric]:.6f}")
    
    print("\nSEVIR Pool-4 Metrics:")
    for metric in sevir_results_pool4["avg"].keys():
        print(f"  {metric.upper()}-POOL4: {sevir_results_pool4['avg'][metric]:.6f}")
    
    print("\nSEVIR Pool-16 Metrics:")
    for metric in sevir_results_pool16["avg"].keys():
        print(f"  {metric.upper()}-POOL16: {sevir_results_pool16['avg'][metric]:.6f}")
    
    print(f"\nAdditional Metrics:")
    print(f"  CRPS: {avg_crps:.6f}")
    print(f"  FVD: {fvd:.6f}")
    
    # 保存结果
    results_file = os.path.join(output_dir, "evaluation_results.pkl")
    with open(results_file, 'wb') as f:
        pickle.dump({
            'final_results': final_results,
            'predictions': all_predictions,
            'ground_truth': all_ground_truth,
            'crps_scores': crps_scores
        }, f)
    
    # 保存详细的文本报告
    report_file = os.path.join(output_dir, "evaluation_report.txt")
    with open(report_file, 'w') as f:
        f.write("=== 6-Frame Forecast Evaluation Report ===\n")
        f.write(f"Evaluation Date: {os.popen('date').read().strip()}\n")
        f.write(f"Number of samples: {len(all_predictions)}\n")
        f.write(f"Data range: [0, 255] VIL Intensity\n")
        f.write(f"Thresholds: {sevir_metrics.threshold_list}\n")
        f.write(f"Model weights: {ldm_weights_fn}\n")
        f.write(f"Autoencoder weights: {autoenc_weights_fn}\n")
        f.write(f"Diffusion iterations: {num_diffusion_iters}\n\n")
        
        f.write("=== SEVIR Standard Results ===\n")
        f.write("Average across all thresholds:\n")
        for metric, value in sevir_results["avg"].items():
            f.write(f"  {metric.upper()}: {value:.6f}\n")
        
        f.write("\nPer-threshold results:\n")
        for threshold in sevir_metrics.threshold_list:
            f.write(f"  Threshold {threshold}:\n")
            for metric, value in sevir_results[threshold].items():
                f.write(f"    {metric.upper()}: {value:.6f}\n")
        
        f.write("\n=== SEVIR Pool-4 Results ===\n")
        for metric, value in sevir_results_pool4["avg"].items():
            f.write(f"  {metric.upper()}-POOL4: {value:.6f}\n")
        
        f.write("\n=== SEVIR Pool-16 Results ===\n")
        for metric, value in sevir_results_pool16["avg"].items():
            f.write(f"  {metric.upper()}-POOL16: {value:.6f}\n")
        
        f.write(f"\n=== Additional Metrics ===\n")
        f.write(f"CRPS: {avg_crps:.6f}\n")
        f.write(f"FVD: {fvd:.6f}\n")
    
    print(f"\nResults saved to:")
    print(f"  - {results_file}")
    print(f"  - {report_file}")
    
    return final_results, all_predictions, all_ground_truth


if __name__ == "__main__":
    # 运行评估
    final_results, predictions, ground_truth = run_evaluation(
        max_samples=100,  # 可以调整这个数值
        batch_size=4     # 可以根据GPU内存调整
    )
    
    print("Evaluation completed!")