import h5py
#/gpfs/home/E23301254/shcast/data/shanghai65.h5
# /gpfs/home/E23301254/vil/2017/SEVIR_VIL_RANDOMEVENTS_2017_0501_0831.h5
# SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5
# SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5
# 打开HDF5文件
with h5py.File('/gpfs/home/E23301254/vil/sevir/11.h5', 'r') as f:
    # 递归打印文件结构
    def print_attrs(name, obj):
        print(f"{name}:")
        if isinstance(obj, h5py.Dataset):
            # 显示数据集形状、数据类型和部分数据
            print(f"  Type: Dataset")
            print(f"  Shape: {obj.shape}")
            print(f"  Dtype: {obj.dtype}")
            # 仅显示前5个元素（避免大数据集卡顿）
            if obj.shape[0] > 0:
                data_sample = obj[:5]  # 取前5个元素
                print(f"  Sample data: {data_sample}")
        elif isinstance(obj, h5py.Group):
            print(f"  Type: Group")
        print("------")
    
    # 遍历文件所有元素
    f.visititems(print_attrs)