import os
import gc
import h5py
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from fire import Fire
from omegaconf import OmegaConf
import random


# Data normalization functions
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


def denormalize_radar_data(normalized_data, min_val=0, max_val=65):
    """
    Denormalize radar data from (-1,1) back to (0,65)
    """
    # Handle -1 values (no echo) -> 0
    denormalized = (normalized_data + 1.0) * (max_val - min_val) / 2.0 + min_val
    denormalized[normalized_data <= -0.99] = 0.0  # Convert -1 back to 0

    return torch.clamp(denormalized, min_val, max_val)


# Helper functions
def activation(act_type="swish"):
    if act_type == "swish":
        return nn.SiLU()
    elif act_type == "gelu":
        return nn.GELU()
    elif act_type == "relu":
        return nn.ReLU()
    elif act_type == "tanh":
        return nn.Tanh()
    elif not act_type:
        return nn.Identity()
    else:
        raise NotImplementedError(act_type)


def normalization(channels, norm_type="group", num_groups=32):
    if norm_type == "batch":
        return nn.BatchNorm3d(channels)
    elif norm_type == "group":
        # 自适应num_groups，确保能被channels整除
        if channels < num_groups:
            # 如果通道数小于组数，使用通道数作为组数
            num_groups = channels
        else:
            # 找到最大的能整除channels的组数，且不超过num_groups
            for g in range(min(num_groups, channels), 0, -1):
                if channels % g == 0:
                    num_groups = g
                    break
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    elif (not norm_type) or (norm_type.lower() == 'none'):
        return nn.Identity()
    else:
        raise NotImplementedError(norm_type)


def kl_from_standard_normal(mean, log_var):
    kl = 0.5 * (log_var.exp() + mean.square() - 1.0 - log_var)
    return kl.mean()


def sample_from_standard_normal(mean, log_var, num=None):
    std = (0.5 * log_var).exp()
    shape = mean.shape

    if num is not None:
        shape = shape[:1] + (num,) + shape[1:]
        mean = mean[:, None, ...]
        std = std[:, None, ...]

    return mean + std * torch.randn(shape, device=mean.device)


# 3D ResBlock implementation
class ResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, resample=None,
                 resample_factor=(1, 1, 1), kernel_size=(3, 3, 3),
                 act='swish', norm='group', norm_kwargs=None,
                 spectral_norm=False, **kwargs):
        super().__init__(**kwargs)

        if in_channels != out_channels:
            self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()

        padding = tuple(k // 2 for k in kernel_size)

        if resample == "down":
            self.resample = nn.AvgPool3d(resample_factor, ceil_mode=True)
            self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size,
                                   stride=resample_factor, padding=padding)
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size,
                                   padding=padding)
        elif resample == "up":
            self.resample = nn.Upsample(scale_factor=resample_factor, mode='trilinear', align_corners=False)
            self.conv1 = nn.ConvTranspose3d(in_channels, out_channels,
                                            kernel_size=kernel_size, padding=padding)
            output_padding = tuple(s - 1 for s in resample_factor)
            self.conv2 = nn.ConvTranspose3d(out_channels, out_channels,
                                            kernel_size=kernel_size,
                                            stride=resample_factor,
                                            padding=padding,
                                            output_padding=output_padding)
        else:
            self.resample = nn.Identity()
            self.conv1 = nn.Conv3d(in_channels, out_channels,
                                   kernel_size=kernel_size, padding=padding)
            self.conv2 = nn.Conv3d(out_channels, out_channels,
                                   kernel_size=kernel_size, padding=padding)

        if isinstance(act, str):
            act = (act, act)
        self.act1 = activation(act_type=act[0])
        self.act2 = activation(act_type=act[1])

        if norm_kwargs is None:
            norm_kwargs = {}
        self.norm1 = normalization(in_channels, norm_type=norm, **norm_kwargs)
        self.norm2 = normalization(out_channels, norm_type=norm, **norm_kwargs)

        if spectral_norm:
            from torch.nn.utils.parametrizations import spectral_norm as sn
            self.conv1 = sn(self.conv1)
            self.conv2 = sn(self.conv2)
            if not isinstance(self.proj, nn.Identity):
                self.proj = sn(self.proj)

    def forward(self, x):
        x_in = self.resample(self.proj(x))
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.act2(x)
        x = self.conv2(x)
        return x + x_in


# Modified 3D Convolutional Encoder - No temporal compression
class ImprovedConv3DEncoder(nn.Module):
    def __init__(self, in_dim=1, base_channels=64):
        """
        Modified 3D Convolutional encoder with NO temporal compression
        Only performs spatial compression: 128x128 -> 32x32
        Time dimension remains unchanged (designed for 6 frames)

        Args:
            in_dim (int): Number of input channels (1 for single-channel 3D data)
            base_channels (int): Base number of channels
        """
        super().__init__()

        # Initial feature extraction (no compression)
        self.initial_conv = nn.Conv3d(
            in_dim, base_channels,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1)
        )

        # Feature processing blocks
        self.res_block1 = ResBlock3D(
            base_channels, base_channels,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels)}
        )

        # Spatial downsampling stage 1: 128x128 -> 64x64 (time unchanged)
        self.spatial_down1 = nn.Conv3d(
            base_channels, base_channels * 2,
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)
        )

        self.res_block2 = ResBlock3D(
            base_channels * 2, base_channels * 2,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels * 2)}
        )

        # Spatial downsampling stage 2: 64x64 -> 32x32 (time unchanged)
        self.spatial_down2 = nn.Conv3d(
            base_channels * 2, base_channels,
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)
        )

        self.res_block3 = ResBlock3D(
            base_channels, base_channels,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels)}
        )

        # Final channel adjustment (no temporal compression)
        self.final_conv = nn.Conv3d(base_channels, 32, kernel_size=1)

    def forward(self, x):
        # x shape: (B, 1, 6, H, W) where H=W=128

        # Feature extraction
        x = self.initial_conv(x)  # (B, 64, 6, 128, 128)
        x = self.res_block1(x)  # (B, 64, 6, 128, 128)

        # Spatial downsampling only
        x = self.spatial_down1(x)  # (B, 128, 6, 64, 64)
        x = self.res_block2(x)  # (B, 128, 6, 64, 64)
        x = self.spatial_down2(x)  # (B, 64, 6, 32, 32)
        x = self.res_block3(x)  # (B, 64, 6, 32, 32)

        # Final channel adjustment (time dimension unchanged)
        x = self.final_conv(x)  # (B, 32, 6, 32, 32)

        return x


# Modified 3D Convolutional Decoder - No temporal expansion
class ImprovedConv3DDecoder(nn.Module):
    def __init__(self, out_dim=1, base_channels=64):
        """
        Modified 3D Convolutional decoder with NO temporal expansion
        Only performs spatial expansion: 32x32 -> 128x128
        Time dimension remains unchanged (designed for 6 frames)

        Args:
            out_dim (int): Number of output channels (1 for single-channel 3D data)
            base_channels (int): Base number of channels
        """
        super().__init__()

        # Initial channel expansion
        self.initial_conv = nn.Conv3d(32, base_channels, kernel_size=1)

        self.res_block1 = ResBlock3D(
            base_channels, base_channels,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels)}
        )

        # Spatial upsampling stage 1: 32x32 -> 64x64 (time unchanged)
        self.spatial_up1 = nn.ConvTranspose3d(
            base_channels, base_channels * 2,
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), output_padding=(0, 1, 1)
        )

        self.res_block2 = ResBlock3D(
            base_channels * 2, base_channels * 2,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels * 2)}
        )

        # Spatial upsampling stage 2: 64x64 -> 128x128 (time unchanged)
        self.spatial_up2 = nn.ConvTranspose3d(
            base_channels * 2, base_channels,
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), output_padding=(0, 1, 1)
        )

        self.res_block3 = ResBlock3D(
            base_channels, base_channels,
            kernel_size=(3, 3, 3),
            norm_kwargs={"num_groups": min(32, base_channels)}
        )

        # Final output convolution
        self.final_conv = nn.Conv3d(
            base_channels, out_dim,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1)
        )

    def forward(self, x):
        # x shape: (B, 32, 6, 32, 32)

        # Channel expansion
        x = self.initial_conv(x)  # (B, 64, 6, 32, 32)
        x = self.res_block1(x)  # (B, 64, 6, 32, 32)

        # Spatial upsampling only
        x = self.spatial_up1(x)  # (B, 128, 6, 64, 64)
        x = self.res_block2(x)  # (B, 128, 6, 64, 64)
        x = self.spatial_up2(x)  # (B, 64, 6, 128, 128)
        x = self.res_block3(x)  # (B, 64, 6, 128, 128)

        # Final output
        x = self.final_conv(x)  # (B, 1, 6, 128, 128)

        return x


# Modified AutoencoderKL for 6-frame reconstruction
class ImprovedAutoencoderKL3D(pl.LightningModule):
    def __init__(self, encoder, decoder, kl_weight=0.01,
                 encoded_channels=32, hidden_width=32, learning_rate=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.hidden_width = hidden_width
        self.to_moments = nn.Conv3d(encoded_channels, 2 * hidden_width, kernel_size=1)
        self.to_decoder = nn.Conv3d(hidden_width, encoded_channels, kernel_size=1)
        self.log_var = nn.Parameter(torch.zeros(size=()))
        self.kl_weight = kl_weight
        self.learning_rate = learning_rate
        self.save_hyperparameters(ignore=['encoder', 'decoder'])

    def encode(self, x):
        h = self.encoder(x)
        moments = self.to_moments(h)
        mean, log_var = torch.chunk(moments, 2, dim=1)
        return mean, log_var

    def decode(self, z):
        z = self.to_decoder(z)
        dec = self.decoder(z)
        return dec

    def forward(self, input, sample_posterior=True):
        mean, log_var = self.encode(input)

        if sample_posterior:
            z = sample_from_standard_normal(mean, log_var)
        else:
            z = mean

        dec = self.decode(z)
        return dec, mean, log_var

    def _loss(self, batch):
        x = batch  # Now just the 6-frame data
        y_pred, mean, log_var = self.forward(x)

        # Reconstruction loss
        rec_loss = F.mse_loss(y_pred, x)

        # KL loss
        kl_loss = kl_from_standard_normal(mean, log_var)

        total_loss = rec_loss + self.kl_weight * kl_loss

        return total_loss, rec_loss, kl_loss

    def training_step(self, batch, batch_idx):
        loss, rec_loss, kl_loss = self._loss(batch)

        # Log metrics
        self.log("train_loss", loss)
        self.log("train_rec_loss", rec_loss)
        self.log("train_kl_loss", kl_loss)

        return loss

    @torch.no_grad()
    def val_test_step(self, batch, batch_idx, split="val"):
        total_loss, rec_loss, kl_loss = self._loss(batch)

        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True}
        self.log(f"{split}_loss", total_loss, **log_params)
        self.log(f"{split}_rec_loss", rec_loss, **log_params)
        self.log(f"{split}_kl_loss", kl_loss, **log_params)

    def validation_step(self, batch, batch_idx):
        self.val_test_step(batch, batch_idx, split="val")

    def test_step(self, batch, batch_idx):
        self.val_test_step(batch, batch_idx, split="test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            betas=(0.5, 0.9),
            weight_decay=1e-3
        )
        reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=5,
            factor=0.5,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": reduce_lr,
                "monitor": "val_rec_loss",
                "frequency": 1,
            },
        }


# Modified radar dataset for 6-frame samples
class RadarDataset6Frame(Dataset):
    def __init__(self, h5_file, data_key='radar_data',
                 transform=None, cache_size=1000, in_memory=False):
        """
        Dataset class for 6-frame radar reconstruction
        Each 24-frame sequence is split into four 6-frame samples

        Args:
            h5_file (str): Path to H5 file
            data_key (str): Key to access data in H5 file
            transform (callable, optional): Optional transform to be applied
            cache_size (int): Size of sample cache
            in_memory (bool): Whether to load entire dataset into memory
        """
        self.h5_file = h5_file
        self.data_key = data_key
        self.transform = transform
        self.cache_size = cache_size
        self.cache = {}
        self.in_memory = in_memory
        self.full_data = None

        # Open file for metadata
        with h5py.File(h5_file, 'r') as f:
            if data_key not in f:
                raise KeyError(f"Key '{data_key}' not found in {h5_file}")
            self.data_shape = f[data_key].shape  # Should be (2332, 24, 128, 128)
            self.data_dtype = f[data_key].dtype

            # Calculate number of samples: each 24-frame sequence gives us 4 samples of 6 frames
            total_sequences = self.data_shape[0]  # 2332
            self.num_samples = total_sequences * 4  # Each sequence provides 4 6-frame samples

            print(f"Data shape: {self.data_shape}")
            print(f"Number of 6-frame samples: {self.num_samples} (each 24-frame sequence -> 4 samples)")

            # Load entire dataset into memory if requested
            if in_memory:
                total_memory_gb = np.prod(self.data_shape) * 4 / (1024 ** 3)  # Assuming float32
                print(f"Loading entire dataset into memory... ({total_memory_gb:.2f} GB)")

                self.full_data = f[data_key][:]
                # Normalize data from (0,65) to (-1,1)
                self.full_data = normalize_radar_data(self.full_data.astype(np.float32))
                print(f"Dataset loaded and normalized. Shape: {self.full_data.shape}")

        self.file_handle = None

    def _get_file_handle(self):
        if self.file_handle is None:
            self.file_handle = h5py.File(self.h5_file, 'r')
        return self.file_handle

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Determine which sequence and which 6-frame split
        sequence_idx = idx // 4
        split_idx = idx % 4  # 0,1,2,3 for four 6-frame segments

        cache_key = (sequence_idx, split_idx)

        # Return from cache if available
        if cache_key in self.cache:
            data_tensor = self.cache[cache_key]
        # Return from memory if dataset is loaded
        elif self.in_memory and self.full_data is not None:
            # Get 24 frames for this sequence
            full_frames = self.full_data[sequence_idx]  # Shape: (24, 128, 128)

            # Extract the appropriate 6-frame segment
            if split_idx == 0:
                # Take first 6 frames (0:6)
                frames = full_frames[:6]  # Shape: (6, 128, 128)
            elif split_idx == 1:
                # Take second 6 frames (6:12)
                frames = full_frames[6:12]  # Shape: (6, 128, 128)
            elif split_idx == 2:
                # Take third 6 frames (12:18)
                frames = full_frames[12:18]  # Shape: (6, 128, 128)
            else:  # split_idx == 3
                # Take last 6 frames (18:24)
                frames = full_frames[18:24]  # Shape: (6, 128, 128)

            # Add channel dimension: (6, 128, 128) -> (1, 6, 128, 128)
            data_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(0)
        # Otherwise read from file
        else:
            h5_file = self._get_file_handle()

            # Read 24 frames for this sequence
            full_frames = h5_file[self.data_key][sequence_idx]  # Shape: (24, 128, 128)

            # Normalize data from (0,65) to (-1,1)
            full_frames = normalize_radar_data(full_frames.astype(np.float32))

            # Extract the appropriate 6-frame segment
            if split_idx == 0:
                # Take first 6 frames (0:6)
                frames = full_frames[:6]  # Shape: (6, 128, 128)
            elif split_idx == 1:
                # Take second 6 frames (6:12)
                frames = full_frames[6:12]  # Shape: (6, 128, 128)
            elif split_idx == 2:
                # Take third 6 frames (12:18)
                frames = full_frames[12:18]  # Shape: (6, 128, 128)
            else:  # split_idx == 3
                # Take last 6 frames (18:24)
                frames = full_frames[18:24]  # Shape: (6, 128, 128)

            # Convert to tensor and add channel dimension
            data_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(0)  # (1, 6, 128, 128)

            # Update cache
            if len(self.cache) < self.cache_size:
                self.cache[cache_key] = data_tensor

        if self.transform:
            data_tensor = self.transform(data_tensor)

        return data_tensor

    def close(self):
        if self.file_handle is not None:
            self.file_handle.close()
            self.file_handle = None
        self.full_data = None
        self.cache = {}


# Simple collate function for 6-frame data
def radar_6frame_collate_fn(batch):
    """
    Simple collate function for 6-frame samples
    All samples have the same shape, so we can stack directly
    """
    return torch.stack(batch, dim=0)


# Setup data loaders for 6-frame reconstruction
def setup_6frame_data_loaders(h5_file, batch_size=32, train_ratio=0.8, val_ratio=0.1,
                               data_key='radar_data', num_workers=8, in_memory=True):
    """
    Setup data loaders for 6-frame radar reconstruction
    """
    # Create dataset
    full_dataset = RadarDataset6Frame(
        h5_file,
        data_key=data_key,
        cache_size=100,
        in_memory=in_memory
    )

    # Calculate split sizes
    dataset_size = len(full_dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    test_size = dataset_size - train_size - val_size

    # Split dataset
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    print(f"Dataset split: {train_size} train, {val_size} validation, {test_size} test")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        drop_last=True,
        collate_fn=radar_6frame_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=radar_6frame_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=radar_6frame_collate_fn,
    )

    # Create data module
    class RadarDataModule6Frame(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.train_loader = train_loader
            self.val_loader = val_loader
            self.test_loader = test_loader
            self.full_dataset = full_dataset

        def train_dataloader(self):
            return self.train_loader

        def val_dataloader(self):
            return self.val_loader

        def test_dataloader(self):
            return self.test_loader

        def teardown(self, stage=None):
            self.full_dataset.close()

    return RadarDataModule6Frame()


# Setup model for 6-frame reconstruction
def setup_6frame_model(model_dir=None, learning_rate=1e-4, precision='bf16'):
    """
    Setup VAE model for 6-frame radar reconstruction
    """
    # Create encoder and decoder for 6-frame 3D data
    enc = ImprovedConv3DEncoder(in_dim=1, base_channels=64)
    dec = ImprovedConv3DDecoder(out_dim=1, base_channels=64)

    # Create 3D AutoencoderKL model
    autoencoder = ImprovedAutoencoderKL3D(
        encoder=enc,
        decoder=dec,
        encoded_channels=32,
        hidden_width=32,
        kl_weight=0.01,
        learning_rate=learning_rate
    )

    # Test the model with 6-frame input
    print("Testing model with 6-frame input:")
    autoencoder.eval()
    with torch.no_grad():
        # Test with 6 frames
        test_input = torch.randn(2, 1, 6, 128, 128)
        encoded = autoencoder.encode(test_input)[0]  # Get mean
        decoded = autoencoder.decode(encoded)
        print(f"6-frame test:")
        print(f"  Input: {test_input.shape}")
        print(f"  Encoded: {encoded.shape} (time preserved: {test_input.shape[2]} -> {encoded.shape[2]})")
        print(f"  Decoded: {decoded.shape}")
        print()

    autoencoder.train()

    # Setup callbacks
    early_stopping = EarlyStopping(
        monitor="val_rec_loss",
        patience=20,
        verbose=True
    )

    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir)

    checkpoint = ModelCheckpoint(
        dirpath=model_dir,
        filename="vae-6frame-{epoch:02d}-{val_rec_loss:.4f}",
        monitor="val_rec_loss",
        every_n_epochs=1,
        save_top_k=3,
        save_last=True
    )

    callbacks = [early_stopping, checkpoint]

    # Get GPU count
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")

    # Configure trainer
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=num_gpus if torch.cuda.is_available() else None,
        max_epochs=200,
        precision=precision,
        strategy='auto',
        callbacks=callbacks,
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        deterministic=False,
        enable_progress_bar=True,
        enable_model_summary=True,
        num_sanity_val_steps=2,
        check_val_every_n_epoch=1,
        logger=True,
    )

    return autoencoder, trainer


# Training function for 6-frame reconstruction
def train_6frame_vae(h5_file, batch_size=16, model_dir="/gpfs/home/E23301254/sevircast/vae_models_6frame/",
                      ckpt_path=None, data_key='radar_data', learning_rate=1e-4,
                      num_workers=4, precision='bf16', in_memory=True):
    """
    Training function for 6-frame VAE reconstruction
    """
    print("Setting up 6-frame data...")
    datamodule = setup_6frame_data_loaders(
        h5_file=h5_file,
        batch_size=batch_size,
        data_key=data_key,
        num_workers=num_workers,
        in_memory=in_memory
    )

    print("Setting up 6-frame model...")
    model, trainer = setup_6frame_model(
        model_dir=model_dir,
        learning_rate=learning_rate,
        precision=precision
    )

    # Print model parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Clean GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Start training
    print("Starting training...")
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

    print("Training complete!")

    # Test model
    print("Testing model...")
    trainer.test(model, datamodule=datamodule)

    # Save final model
    final_model_path = os.path.join(model_dir, "vae_6frame_final.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to: {final_model_path}")

    # Clean up
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return model


def main(h5_file="/gpfs/home/E23301254/vil/sevir/sevir.h5", config=None, **kwargs):
    """
    Main function for 6-frame VAE training

    Args:
        h5_file (str): Path to the H5 file containing radar data
        config (str): Path to configuration file
        **kwargs: Configuration overrides
    """
    # Default configuration
    default_config = {
        'batch_size': 64,
        'model_dir': "/gpfs/home/E23301254/sevircast/sevir_vae_models_6frame/",
        'data_key': 'radar_data',
        'learning_rate': 1e-4,
        'num_workers': 8,
        'precision': 'bf16',
        'in_memory': True,
    }

    config_dict = default_config.copy()

    if config is not None:
        config_from_file = OmegaConf.load(config)
        config_dict.update(config_from_file)

    # Update with command line arguments
    config_dict.update(kwargs)

    # Override with h5_file if provided
    if h5_file:
        config_dict['h5_file'] = h5_file

    # Check for H5 file path
    if 'h5_file' not in config_dict or not config_dict['h5_file']:
        raise ValueError("H5 file path must be provided either directly or in config file")

    # Print training configuration
    print("6-Frame VAE Training Configuration:")
    for key, value in config_dict.items():
        print(f"  {key}: {value}")
    print()

    # Check CUDA availability
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
        gpu_memory = [torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) for i in range(num_gpus)]

        print(f"Using {num_gpus} GPUs for training:")
        for i in range(num_gpus):
            print(f"  GPU {i}: {gpu_names[i]} ({gpu_memory[i]:.1f} GB)")
    else:
        print("Warning: No CUDA devices detected! Using CPU training")
    print()

    # Clean GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Start training
    model = train_6frame_vae(**config_dict)
    return model


if __name__ == "__main__":
    Fire(main)