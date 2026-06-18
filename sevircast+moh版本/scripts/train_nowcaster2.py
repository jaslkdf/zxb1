import gc

from fire import Fire
import torch
from omegaconf import OmegaConf
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split


def normalize_radar_data(data, min_val=0, max_val=65):
    """
    Normalize radar data from (0,65) to (-1,1)
    where -1 represents no echo or invalid values (0 in original data)
    """
    # Convert 0 values to -1 (no echo)
    # Convert 1-65 values to (-0.96, 1) range
    normalized = 2.0 * (data - min_val) / (max_val - min_val) - 1.0
    
    # Ensure 0 values become -1
    normalized[data == 0] = -1.0
    
    return normalized


# 修改后的数据集类 - 6帧预测6帧
class RadarDataset(Dataset):
    def __init__(self, data, input_frames=6, output_frames=6):
        """
        data: numpy数组, 形状为(num_samples, 24, 128, 128)
        input_frames: 输入帧数(历史帧) - 修改为6帧
        output_frames: 输出帧数(未来需要预测的帧) - 修改为6帧
        
        每个24帧样本被分为两个12帧样本：
        - 样本1: 前12帧 (0:12)，用前6帧预测后6帧
        - 样本2: 后12帧 (12:24)，用前6帧预测后6帧
        """
        self.data = data
        self.input_frames = input_frames
        self.output_frames = output_frames
        self.total_frames = input_frames + output_frames  # 12帧
        self.original_samples = data.shape[0]
        
        print(f"Dataset info:")
        print(f"  Original 24-frame samples: {self.original_samples}")
        print(f"  Each 24-frame sample -> 2 samples of 12 frames")
        print(f"  Total 12-frame samples: {self.__len__()}")
        print(f"  Each 12-frame sample: {input_frames} input + {output_frames} output frames")
        
    def __len__(self):
        # 每个24帧样本产生2个12帧样本
        return self.original_samples * 2
    
    def __getitem__(self, idx):
        # 确定是哪个原始样本的哪个12帧段
        original_idx = idx // 2  # 原始样本索引
        segment_idx = idx % 2    # 0表示前12帧，1表示后12帧
        
        # 获取原始24帧样本
        original_sample = self.data[original_idx]  # (24, 128, 128)
        
        # 根据segment_idx选择对应的12帧段
        if segment_idx == 0:
            # 前12帧: 0:12
            twelve_frame_sample = original_sample[:12]  # (12, 128, 128)
        else:
            # 后12帧: 12:24
            twelve_frame_sample = original_sample[12:24]  # (12, 128, 128)
        
        # 从12帧中分割前6帧作为输入，后6帧作为目标
        input_data = twelve_frame_sample[:self.input_frames]   # (6, 128, 128)
        target_data = twelve_frame_sample[self.input_frames:self.input_frames+self.output_frames]  # (6, 128, 128)
        
        # 使用与VAE一致的归一化方法
        input_data = normalize_radar_data(input_data.astype(np.float32))
        target_data = normalize_radar_data(target_data.astype(np.float32))
        
        # 转换为torch张量并添加通道维度
        input_data = torch.from_numpy(input_data).float().unsqueeze(0)  # (1, 6, 128, 128)
        target_data = torch.from_numpy(target_data).float().unsqueeze(0)  # (1, 6, 128, 128)
        
        return input_data, target_data


# 修改后的数据模块
class RadarDataModule(pl.LightningDataModule):
    def __init__(self, data_path, batch_size=8, input_frames=6, output_frames=6, split_ratio=(0.8, 0.1, 0.1)):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.input_frames = input_frames
        self.output_frames = output_frames
        self.split_ratio = split_ratio
        
    def prepare_data(self):
        # 读取h5文件
        with h5py.File(self.data_path, 'r') as f:
            data = f['radar_data'][:]  # 假设数据在'radar_data'数据集下
        
        print(f"Original data shape: {data.shape}")
        
        # 数据总量（原始24帧样本数量）
        num_original_samples = data.shape[0]
        
        # 划分训练、验证、测试集(8:1:1) - 基于原始样本进行划分
        idx = np.arange(num_original_samples)
        train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42)
        val_idx, test_idx = train_test_split(test_idx, test_size=0.5, random_state=42)
        
        print(f"Original sample split:")
        print(f"  Train: {len(train_idx)} samples")
        print(f"  Validation: {len(val_idx)} samples") 
        print(f"  Test: {len(test_idx)} samples")
        print(f"After conversion to 12-frame samples:")
        print(f"  Train: {len(train_idx) * 2} samples")
        print(f"  Validation: {len(val_idx) * 2} samples")
        print(f"  Test: {len(test_idx) * 2} samples")
        
        # 存储原始数据和索引
        self.data = data
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx
        
    def setup(self, stage=None):
        # 创建各数据集
        self.train_dataset = RadarDataset(
            self.data[self.train_idx],
            self.input_frames,
            self.output_frames
        )
        
        self.val_dataset = RadarDataset(
            self.data[self.val_idx],
            self.input_frames,
            self.output_frames
        )
        
        self.test_dataset = RadarDataset(
            self.data[self.test_idx],
            self.input_frames,
            self.output_frames
        )
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)
    
    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)


# 修改后的数据设置函数
def setup_data(
    future_timesteps=6,  # 修改为6帧
    use_obs=True,
    batch_size=8,
    data_path="/gpfs/home/E23301254/vil/sevir/sevir.h5"
):
    """
    设置数据加载模块
    
    参数:
    future_timesteps - 需要预测的未来帧数(修改为6帧)
    use_obs - 是否使用观测数据(本实现中始终为True)
    batch_size - 批次大小
    data_path - 数据文件路径
    
    数据处理逻辑:
    - 每个24帧样本被分为两个12帧样本
    - 每个12帧样本用前6帧预测后6帧
    - 数据集大小翻倍（每个原始样本产生2个训练样本）
    """
    
    print("Setting up data for 6-frame prediction task:")
    print("  Task: Use 6 historical frames to predict 6 future frames")
    print("  Each 24-frame sample -> 2 samples of 12 frames")
    print("  Each 12-frame sample: 6 input + 6 output frames")
    
    # 创建数据模块
    datamodule = RadarDataModule(
        data_path=data_path,
        batch_size=batch_size,
        input_frames=6,           # 历史6帧
        output_frames=future_timesteps  # 未来6帧
    )
    
    # 准备和设置数据
    datamodule.prepare_data()
    datamodule.setup()
    
    return datamodule

