import gc
from fire import Fire
import torch
from omegaconf import OmegaConf
import predauc4
#from ldcast.models.autoenc import autoenc, encoder
from ldcast.models.genforecast import analysis, training, unet
from train_nowcaster2 import setup_data

def setup_model(
    num_timesteps=6,  # 修改：从12改为6，因为现在预测6帧
    model_dir="/gpfs/home/E23301254/sevircast/models/test/",
    autoenc_weights_fn="/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/vae_6frame_final.pt",  # 修改：使用6帧VAE权重
    use_obs=True,
    lr=1e-4
):
    # VAE模型设置（用于6帧数据）
    enc = predauc4.ImprovedConv3DEncoder()
    dec = predauc4.ImprovedConv3DDecoder()
    autoencoder_obs = predauc4.ImprovedAutoencoderKL3D(enc, dec)
    autoencoder_obs.load_state_dict(torch.load(autoenc_weights_fn))
    
    autoencoders = []
    input_patches = []
    input_size_ratios = []
    embed_dim = []
    analysis_depth = []
    
    if use_obs:
        autoencoders.append(autoencoder_obs)
        input_patches.append(1)
        input_size_ratios.append(1)
        embed_dim.append(128)
        analysis_depth.append(4)
    
    # analysis_net = analysis.AFNONowcastNetCascade(
    #     autoencoders,
    #     input_patches=input_patches,
    #     input_size_ratios=input_size_ratios,
    #     train_autoenc=False,
    #     output_patches=num_timesteps,
    #     cascade_depth=3,
    #     embed_dim=embed_dim,
    #     analysis_depth=analysis_depth
    # )
    
    analysis_net = analysis.AFNONowcastNetCascade(
        autoencoders,
        cascade_depth=4,
        embed_dim=32
    )
    
    model = unet.ST_DiT(
        time_length=6,  # 修改：从12改为6，匹配6帧输出
        input_sizeh=32,
        input_sizew=32,
        hidden_size=640,
        num_heads=8,
        depth=[2, 3, 4, 3, 2],
        mlp_ratio=2,
        out_channels=32,
    )
    
    (ldm, trainer) = training.setup_genforecast_training(
        model, autoencoder_obs, context_encoder=analysis_net,
        model_dir=model_dir, lr=lr
    )
    
    gc.collect()
    return (ldm, trainer)

def train(
    future_timesteps=6,  # 修改：从12改为6，对应6帧预测
    use_obs=True,
    sample_shape=(4,4),
    batch_size=32,
    sampler=None,
    ckpt_path=None,
    initial_weights=None,
    strict_weights=True,
    model_dir="/gpfs/home/E23301254/sevircast/sevirmodels_6frame",  # 修改：添加6frame标识
    data_path="/gpfs/home/E23301254/vil/sevir/sevir.h5",
    lr=1e-4
):
    if sampler is None:
        sampler_file = None
    else:
        sampler_file = {
            s: f"{sampler}_{s}.pkl" for s in ["test", "train", "valid"]
        }
    
    print("Loading data for 6-frame prediction...")
    datamodule = setup_data(
        future_timesteps=future_timesteps,
        use_obs=use_obs,
        batch_size=batch_size,
        data_path=data_path
    )
    
    print("Setting up model for 6-frame prediction...")
    (model, trainer) = setup_model(
        num_timesteps=future_timesteps,  # 修改：直接使用future_timesteps=6
        use_obs=use_obs,
        model_dir=model_dir,
        lr=lr
    )
    
    if initial_weights is not None:
        print(f"Loading weights from {initial_weights}...")
        model.load_state_dict(
            torch.load(initial_weights, map_location=model.device),
            strict=strict_weights
        )
    
    print("Starting training for 6-frame prediction task...")
    print(f"Task: Use 6 historical frames to predict 6 future frames")
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

def main(config=None, **kwargs):
    config = OmegaConf.load(config) if (config is not None) else {}
    config.update(kwargs)
    train(**config)

if __name__ == "__main__":
    Fire(main)