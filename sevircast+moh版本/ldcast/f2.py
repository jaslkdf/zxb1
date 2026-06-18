import contextlib
import gc

import numpy as np
import torch
import torch.multiprocessing as mp

from .features.transform import Antialiasing
from .models.autoenc import autoenc, encoder
from .models.genforecast import analysis, unet
from .models.diffusion import diffusion, plms
from scripts import predauc4

class Forecast:
    def __init__(
        self,
        *,
        ldm_weights_fn,
        autoenc_weights_fn,
        gpu='auto',
        past_timesteps=6,        # 修改：从12改为6
        future_timesteps=6,      # 修改：从12改为6
        autoenc_time_ratio=1,
        autoenc_hidden_dim=32,
        verbose=True,
        input_height=128,
        input_width=128,
        data_range=(0, 255),     # 新增：数据范围参数
    ):
        self.ldm_weights_fn = ldm_weights_fn
        self.autoenc_weights_fn = autoenc_weights_fn
        self.verbose = verbose
        self.past_timesteps = past_timesteps
        self.future_timesteps = future_timesteps
        self.autoenc_time_ratio = autoenc_time_ratio
        self.autoenc_hidden_dim = autoenc_hidden_dim
        self.input_height = input_height
        self.input_width = input_width
        self.data_range = data_range  # 新增：存储数据范围
        self.antialiasing = Antialiasing()

        if self.verbose:
            print(f"=== Forecast Model Configuration ===")
            print(f"Historical timesteps: {self.past_timesteps}")
            print(f"Forecast timesteps: {self.future_timesteps}")
            print(f"Input size: {self.input_height} x {self.input_width}")
            print(f"Data range: [{self.data_range[0]}, {self.data_range[1]}] VIL Intensity")

        # setup LDM
        self.ldm = self._init_model()
        if gpu is not None:
            if gpu == 'auto':
                if torch.cuda.device_count() > 0:
                    self.ldm.to(device="cuda")
                    if self.verbose:
                        print(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                self.ldm.to(device=f"cuda:{gpu}")
                if self.verbose:
                    print(f"Using GPU {gpu}: {torch.cuda.get_device_name(gpu)}")
        else:
            if self.verbose:
                print("Using CPU")

        # setup sampler
        self.sampler = plms.PLMSSampler(self.ldm)

        gc.collect()

    def _init_model(self):
        # setup autoencoder        
        enc = predauc4.ImprovedConv3DEncoder()
        dec = predauc4.ImprovedConv3DDecoder()
        autoencoder_obs = predauc4.ImprovedAutoencoderKL3D(enc, dec)
        autoencoder_obs.load_state_dict(torch.load(self.autoenc_weights_fn))

        autoencoders = [autoencoder_obs]
        # 根据新的past_timesteps自动调整
        input_patches = [self.past_timesteps//self.autoenc_time_ratio]
        input_size_ratios = [1]
        embed_dim = [128]
        analysis_depth = [4]

        if self.verbose:
            print(f"Input patches: {input_patches}")

        # setup forecaster - 根据6帧输入调整参数
        analysis_net = analysis.AFNONowcastNetCascade(
            autoencoders,
            cascade_depth=4,
            embed_dim=32
        )

        # setup denoiser - 调整时间长度以适应6帧预测
        # time_length计算：根据6帧预测调整
        time_length = 6  # 修改：直接设置为6，匹配6帧预测
        
        if self.verbose:
            print(f"Denoiser time_length: {time_length}")
        
        denoiser = unet.ST_DiT(
            time_length=time_length,  # 修改：设置为6帧
            input_sizeh=self.input_height//4,  # 根据autoencoder的下采样比例调整
            input_sizew=self.input_width//4,   # 根据autoencoder的下采样比例调整
            hidden_size=640,
            num_heads=8,
            depth=[2, 3, 4, 3, 2],
            mlp_ratio=2,
            attn_type='v2',
            out_channels=32,
            posemb_type='rope2d'
        )
        
        # create LDM
        ldm = diffusion.LatentDiffusion(denoiser, autoencoder_obs, 
            context_encoder=analysis_net)
        ldm.load_state_dict(torch.load(self.ldm_weights_fn))

        return ldm
    
    def __call__(
        self,
        R_past,
        num_diffusion_iters=50
    ):
        # 验证输入形状
        if len(R_past.shape) != 3:
            raise ValueError(f"Expected 3D input (time, height, width), got shape {R_past.shape}")
        
        if R_past.shape[0] != self.past_timesteps:
            raise ValueError(f"Expected {self.past_timesteps} timesteps, got {R_past.shape[0]}")
        
        if R_past.shape[1] != self.input_height or R_past.shape[2] != self.input_width:
            raise ValueError(f"Expected input size ({self.input_height}, {self.input_width}), got ({R_past.shape[1]}, {R_past.shape[2]})")
        
        if self.verbose:
            print(f"Input data shape: {R_past.shape}")
            print(f"Input data range: [{R_past.min():.2f}, {R_past.max():.2f}]")

        # preprocess inputs and setup correct input shape
        x = self.transform_precip(R_past)
      
        timesteps = self.input_timesteps(x)        
        future_patches = self.future_timesteps // self.autoenc_time_ratio
        gen_shape = (self.autoenc_hidden_dim, future_patches) + \
            (x.shape[-2]//4, x.shape[-1]//4)
        
        if self.verbose:
            print(f"Generation shape: {gen_shape}")
            print(f"Running diffusion with {num_diffusion_iters} iterations...")
        
        # 修复：正确构造conditioning格式
        conditioning = [x, timesteps]
        
        # run LDM sampler
        with contextlib.redirect_stdout(None):
            (s, intermediates) = self.sampler.sample(
                num_diffusion_iters, 
                x.shape[0],  # batch_size
                gen_shape,
                x,
                # conditioning,
                progbar=self.verbose
            )

        # postprocess outputs
        y_pred = self.ldm.autoencoder.decode(s)
        R_pred = self.inv_transform_precip(y_pred)

        if self.verbose:
            print(f"Output shape: {R_pred[0,...].shape}")
            print(f"Output range: [{R_pred[0,...].min():.2f}, {R_pred[0,...].max():.2f}]")

        return R_pred[0,...]

    def transform_precip(self, R):
        """
        数据预处理：将(0,255)范围的VIL数据转换为模型输入格式
        """
        x = R.copy().astype(np.float32)
        
        min_val, max_val = self.data_range
        
        # 验证输入数据范围
        if self.verbose and (x.min() < min_val or x.max() > max_val):
            print(f"Warning: Input data range [{x.min():.2f}, {x.max():.2f}] exceeds expected [{min_val}, {max_val}]")
        
        # 数据预处理步骤：
        # 1. 确保数据在指定范围内
        x = np.clip(x, min_val, max_val)
        
        # 2. 记录原来的0值位置（无回波区域）
        zero_mask = (R == 0)
        
        # 3. 归一化到(-1, 1)
        # 将[min_val, max_val]范围映射到[-1, 1]
        x = (x / max_val) * 2.0 - 1.0
        
        # 4. 原来的0值（无回波）设为-1
        x[zero_mask] = -1.0
        
        # 5. 添加batch和channel维度
        x = x.reshape((1,) + x.shape)
        x = x.reshape((1,) + x.shape)
        
        return torch.Tensor(x).to(device=self.ldm.device)

    def inv_transform_precip(self, x):        
        """
        逆变换：将模型输出转换回(0,255)范围的VIL数据
        """
        min_val, max_val = self.data_range
        
        # 逆归一化：从(-1, 1)回到[min_val, max_val]
        x_cpu = x.to(device='cpu')
        
        # 将(-1, 1)映射回[min_val, max_val]
        R = (x_cpu + 1.0) / 2.0 * max_val
        
        # 处理无效值：-1对应的是原来的0值（无回波）
        invalid_mask = (x_cpu <= -0.99)  # 考虑数值精度
        R[invalid_mask] = 0.0
        
        # 确保数值在合理范围内
        R = torch.clamp(R, min_val, max_val)
        
        # 处理原来的无回波区域
        R[invalid_mask] = 0.0
        
        R = R[:,0,...]
        return R.numpy()

    def input_timesteps(self, x):
        """
        生成输入时间步，根据6帧历史数据调整
        """
        batch_size = x.shape[0]
        # 修改：根据实际的历史帧数调整时间步
        t0 = -self.past_timesteps + 1
        t1 = 1
        timesteps = torch.arange(t0, t1,
            dtype=x.dtype, device=self.ldm.device)
        return timesteps.unsqueeze(0).expand(batch_size,-1)


class ForecastDistributed:
    def __init__(
        self,
        ldm_weights_fn,
        autoenc_weights_fn,
        past_timesteps=6,        # 修改：从12改为6
        future_timesteps=6,      # 修改：从12改为6
        autoenc_time_ratio=1,
        autoenc_hidden_dim=32,
        verbose=True,
        input_height=128,
        input_width=128,
        data_range=(0, 255),     # 新增：数据范围参数
    ):
        self.verbose = verbose
        self.past_timesteps = past_timesteps
        self.future_timesteps = future_timesteps
        self.autoenc_time_ratio = autoenc_time_ratio
        self.autoenc_hidden_dim = autoenc_hidden_dim
        self.input_height = input_height
        self.input_width = input_width
        self.data_range = data_range  # 新增：存储数据范围
        
        if self.verbose:
            print(f"=== Distributed Forecast Configuration ===")
            print(f"Historical timesteps: {self.past_timesteps}")
            print(f"Forecast timesteps: {self.future_timesteps}")
            print(f"Data range: [{self.data_range[0]}, {self.data_range[1]}] VIL Intensity")
            print(f"Available GPUs: {torch.cuda.device_count()}")
       
        # start worker processes
        context = mp.get_context('spawn')
        self.input_queue = context.Queue()
        self.output_queue = context.Queue()
        process_kwargs = {
            "past_timesteps": past_timesteps,
            "future_timesteps": future_timesteps,
            "ldm_weights_fn": ldm_weights_fn,
            "autoenc_weights_fn": autoenc_weights_fn,
            "autoenc_time_ratio": autoenc_time_ratio,
            "autoenc_hidden_dim": autoenc_hidden_dim,
            "input_height": input_height,
            "input_width": input_width,
            "data_range": data_range,  # 新增：传递数据范围
            "verbose": False  # 关闭worker进程的详细输出避免混乱
        }
        self.num_procs = max(1, torch.cuda.device_count())
        self.compute_procs = mp.spawn(
            _compute_process,
            args=(self.input_queue, self.output_queue, process_kwargs),
            nprocs=self.num_procs,
            join=False            
        )

        # wait for worker processes to be ready
        for _ in range(self.num_procs):
            self.output_queue.get()
            
        if self.verbose:
            print(f"Started {self.num_procs} worker processes")

        gc.collect()

    def __call__(
        self,
        R_past,
        ensemble_members=1,
        num_diffusion_iters=50
    ):
        if self.verbose:
            print(f"Running ensemble forecast with {ensemble_members} members...")
            
        # 验证输入
        if R_past.shape[1] != self.past_timesteps:
            raise ValueError(f"Expected {self.past_timesteps} timesteps, got {R_past.shape[1]}")
        
        # send samples to compute processes
        for (i, R_past_sample) in enumerate(R_past):
            for j in range(ensemble_members):
                self.input_queue.put((R_past_sample, num_diffusion_iters, i, j))
        
        # build output array
        pred_shape = (R_past.shape[0], self.future_timesteps) + \
            R_past.shape[2:] + (ensemble_members,)
        R_pred = np.empty(pred_shape, R_past.dtype)
        
        if self.verbose:
            print(f"Expected output shape: {pred_shape}")
        
        # gather outputs from processes
        predictions_needed = R_past.shape[0] * ensemble_members
        for _ in range(predictions_needed):
            (R_pred_sample, i, j) = self.output_queue.get()
            R_pred[i,...,j] = R_pred_sample

        if self.verbose:
            print(f"Completed {predictions_needed} predictions")

        return R_pred

    def __del__(self):
        try:
            for _ in range(self.num_procs):
                self.input_queue.put(None)
            self.compute_procs.join()
        except:
            pass  # 避免析构时的错误


def _compute_process(process_index, input_queue, output_queue, kwargs):
    """
    计算进程函数
    """
    gpu = process_index if (torch.cuda.device_count() > 0) else None
    fc = Forecast(gpu=gpu, **kwargs)
    output_queue.put("Ready") # signal process ready to accept inputs

    while (data := input_queue.get()) is not None:
        (R_past, num_diffusion_iters, sample, member) = data
        R_pred = fc(R_past, num_diffusion_iters=num_diffusion_iters)
        output_queue.put((R_pred, sample, member))


# 添加便利函数用于快速测试
def create_forecast_model(
    ldm_weights_fn,
    autoenc_weights_fn,
    gpu='auto',
    verbose=True,
    data_range=(0, 255)  # 新增：默认VIL数据范围
):
    """
    创建6帧预测模型的便利函数，适配VIL数据
    """
    return Forecast(
        ldm_weights_fn=ldm_weights_fn,
        autoenc_weights_fn=autoenc_weights_fn,
        gpu=gpu,
        past_timesteps=6,  # 修改：从12改为6
        future_timesteps=6,  # 修改：从12改为6
        data_range=data_range,  # 新增：数据范围
        verbose=verbose
    )


def create_distributed_forecast_model(
    ldm_weights_fn,
    autoenc_weights_fn,
    verbose=True,
    data_range=(0, 255)  # 新增：默认VIL数据范围
):
    """
    创建分布式6帧预测模型的便利函数，适配VIL数据
    """
    return ForecastDistributed(
        ldm_weights_fn=ldm_weights_fn,
        autoenc_weights_fn=autoenc_weights_fn,
        past_timesteps=6,  # 修改：从12改为6
        future_timesteps=6,  # 修改：从12改为6
        data_range=data_range,  # 新增：数据范围
        verbose=verbose
    )


# 数据验证函数
def validate_input_data(R_past, expected_timesteps=6, data_range=(0, 255)):  # 修改：适配新数据范围
    """
    验证输入数据的格式和范围，适配VIL数据
    """
    if len(R_past.shape) != 3:
        raise ValueError(f"Expected 3D input (time, height, width), got shape {R_past.shape}")
    
    if R_past.shape[0] != expected_timesteps:
        raise ValueError(f"Expected {expected_timesteps} timesteps, got {R_past.shape[0]}")
    
    min_val, max_val = data_range
    if R_past.min() < min_val or R_past.max() > max_val:
        print(f"Warning: Data range [{R_past.min():.2f}, {R_past.max():.2f}] outside expected [{min_val}, {max_val}]")
    
    return True


# 专用于VIL数据的预处理函数
def preprocess_vil_data(data, target_range=(0, 255)):
    """
    VIL数据专用预处理函数
    
    Args:
        data: 输入VIL数据
        target_range: 目标数据范围，默认(0, 255)
    
    Returns:
        处理后的数据
    """
    data = np.array(data, dtype=np.float32)
    
    # 确保数据在目标范围内
    min_val, max_val = target_range
    data = np.clip(data, min_val, max_val)
    
    print(f"VIL data preprocessed: shape={data.shape}, range=[{data.min():.2f}, {data.max():.2f}]")
    
    return data


def postprocess_vil_data(data, target_range=(0, 255)):
    """
    VIL数据专用后处理函数
    
    Args:
        data: 模型输出数据
        target_range: 目标数据范围，默认(0, 255)
    
    Returns:
        后处理的数据
    """
    data = np.array(data, dtype=np.float32)
    
    # 确保数据在目标范围内
    min_val, max_val = target_range
    data = np.clip(data, min_val, max_val)
    
    # 处理无效值
    data[data < 0] = 0
    
    print(f"VIL data postprocessed: shape={data.shape}, range=[{data.min():.2f}, {data.max():.2f}]")
    
    return data