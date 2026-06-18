import os
import numpy as np
import h5py
from pathlib import Path
import re

def read_txt_file(filepath):
    """
    读取txt文件，跳过前两行，返回128*128的降水数据
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # 跳过前两行描述信息，从第三行开始读取
        data_lines = lines[2:]
        
        # 将数据转换为numpy数组
        data = []
        for line in data_lines:
            # 分割每行的数据
            row = [float(x) for x in line.strip().split()]
            if len(row) > 0:  # 确保不是空行
                data.append(row)
        
        # 转换为numpy数组
        data_array = np.array(data)
        
        # 确保是128*128的形状
        if data_array.shape[0] >= 128 and data_array.shape[1] >= 128:
            data_array = data_array[:128, :128]
        else:
            print(f"警告: {filepath} 数据形状不足128*128: {data_array.shape}")
            # 填充到128*128
            padded = np.zeros((128, 128))
            padded[:data_array.shape[0], :data_array.shape[1]] = data_array
            data_array = padded
            
        return data_array
    except Exception as e:
        print(f"读取文件 {filepath} 时出错: {e}")
        return None

def preprocess_data(data):
    """
    数据预处理：
    1. 将数据截断到(0, 20)范围
    2. 映射到(0, 255)
    """
    # 截断到(0, 20)
    data = np.clip(data, 0, 5)
    
    # 映射到(0, 255)
    # 公式: new_value = (value / 20) * 255
    data = (data / 5.0) * 255.0
    
    # 转换为uint8类型以节省空间
    data = data.astype(np.uint8)
    
    return data

def natural_sort_key(filename):
    """
    自然排序的key函数，确保文件按正确顺序排列
    例如: file1.txt, file2.txt, ..., file10.txt
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', str(filename))]

def process_subfolder(subfolder_path, frames_per_sample=25):
    """
    处理单个子文件夹，返回所有样本
    """
    # 获取所有txt文件并排序
    txt_files = sorted([f for f in os.listdir(subfolder_path) if f.endswith('.txt')],
                      key=natural_sort_key)
    
    if len(txt_files) == 0:
        print(f"警告: {subfolder_path} 中没有txt文件")
        return None
    
    print(f"处理文件夹: {subfolder_path}, 共 {len(txt_files)} 个文件")
    
    # 读取所有帧
    all_frames = []
    for txt_file in txt_files:
        filepath = os.path.join(subfolder_path, txt_file)
        frame_data = read_txt_file(filepath)
        if frame_data is not None:
            all_frames.append(frame_data)
    
    if len(all_frames) == 0:
        print(f"警告: {subfolder_path} 中没有有效数据")
        return None
    
    # 计算可以生成的样本数量
    num_samples = len(all_frames) // frames_per_sample
    
    if num_samples == 0:
        print(f"警告: {subfolder_path} 中帧数不足 {frames_per_sample}，跳过")
        return None
    
    print(f"  有效帧数: {len(all_frames)}, 生成样本数: {num_samples}")
    
    # 创建样本数组
    samples = []
    for i in range(num_samples):
        start_idx = i * frames_per_sample
        end_idx = start_idx + frames_per_sample
        
        # 提取25帧
        sample_frames = all_frames[start_idx:end_idx]
        
        # 堆叠成 128*128*25 的形状
        sample = np.stack(sample_frames, axis=-1)  # shape: (128, 128, 25)
        
        # 数据预处理
        sample = preprocess_data(sample)
        
        samples.append(sample)
    
    # 合并所有样本: N*128*128*25
    samples_array = np.stack(samples, axis=0)
    
    return samples_array

def process_all_folders(root_folder, output_filepath, frames_per_sample=25):
    """
    处理所有子文件夹并合并保存为一个H5文件
    """
    # 创建输出文件夹
    output_dir = os.path.dirname(output_filepath)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有样本
    all_samples = []
    total_samples = 0
    
    # 遍历01-20的子文件夹
    for i in range(1, 21):
        subfolder_name = f"{i:02d}"  # 格式化为01, 02, ..., 20
        subfolder_path = os.path.join(root_folder, subfolder_name)
        
        if not os.path.exists(subfolder_path):
            print(f"警告: 子文件夹 {subfolder_path} 不存在，跳过")
            continue
        
        print(f"\n{'='*50}")
        print(f"处理子文件夹: {subfolder_name}")
        print(f"{'='*50}")
        
        # 处理子文件夹
        samples = process_subfolder(subfolder_path, frames_per_sample)
        
        if samples is not None:
            all_samples.append(samples)
            total_samples += samples.shape[0]
            print(f"  子文件夹 {subfolder_name} 样本数: {samples.shape[0]}")
    
    if len(all_samples) == 0:
        print("\n错误: 没有生成任何样本！")
        return
    
    print(f"\n{'='*50}")
    print(f"合并所有样本...")
    print(f"{'='*50}")
    print(f"总样本数: {total_samples}")
    
    # 合并所有样本为一个数组
    merged_samples = np.concatenate(all_samples, axis=0)
    
    print(f"最终数据形状: {merged_samples.shape}")
    print(f"数据类型: {merged_samples.dtype}")
    print(f"数据范围: [{merged_samples.min()}, {merged_samples.max()}]")
    
    # 保存为H5文件
    print(f"\n保存到: {output_filepath}")
    with h5py.File(output_filepath, 'w') as hf:
        hf.create_dataset('vil', data=merged_samples, compression='gzip', compression_opts=6)
    
    print(f"成功保存!")
    
    # 显示每个子文件夹的样本统计
    print(f"\n{'='*50}")
    print("各子文件夹样本统计:")
    print(f"{'='*50}")
    for i, samples in enumerate(all_samples):
        print(f"  子文件夹 {i+1:02d}: {samples.shape[0]} 个样本")

def main():
    """
    主函数
    """
    # 设置路径
    root_folder = "/gpfs/home/E23301254/vil/wannan_rain"  # 替换为你的根文件夹路径
    output_filepath = "/gpfs/home/E23301254/vil/wannan_rain.h5"  # 替换为你的输出H5文件路径
    
    # 每个样本包含的帧数
    frames_per_sample = 25
    
    print("开始处理降水数据...")
    print(f"根文件夹: {root_folder}")
    print(f"输出文件: {output_filepath}")
    print(f"每样本帧数: {frames_per_sample}")
    print("\n")
    
    # 处理所有文件夹并合并
    process_all_folders(root_folder, output_filepath, frames_per_sample)
    
    print("\n" + "="*50)
    print("所有处理完成!")
    print("="*50)

# 验证H5文件的函数（可选）
def verify_h5_file(h5_filepath):
    """
    验证生成的H5文件
    """
    print(f"\n验证H5文件: {h5_filepath}")
    print("="*50)
    
    with h5py.File(h5_filepath, 'r') as f:
        print(f"H5文件中的键: {list(f.keys())}")
        
        data = f['vil'][:]
        print(f"数据形状: {data.shape}")
        print(f"数据类型: {data.dtype}")
        print(f"数据范围: [{data.min()}, {data.max()}]")
        print(f"数据大小: {data.nbytes / (1024**2):.2f} MB")
        
        # 显示前几个样本的统计信息
        print(f"\n前5个样本的统计:")
        for i in range(min(5, data.shape[0])):
            sample = data[i]
            print(f"  样本 {i}: 均值={sample.mean():.2f}, 标准差={sample.std():.2f}, "
                  f"最小值={sample.min()}, 最大值={sample.max()}")

if __name__ == "__main__":
    main()
    
    # 如果需要验证生成的H5文件，取消下面的注释
    # verify_h5_file("/path/to/your/output/folder/precipitation_data.h5")