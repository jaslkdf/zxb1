from datetime import timedelta
import gc
import gzip
import os
import pickle

import numpy as np

from ldcast.features import batch, patches, split, transform

file_dir = os.path.dirname(os.path.abspath(__file__))

def auto_generate_bins(raw, n_bins=10):
    """修复版本：确保bins覆盖全部数据范围"""
    patches_sample = raw["train"]["WN"]["patches"][:5000]
    scale = raw["train"]["WN"]["scale"]
    actual_values = scale[patches_sample.flatten()]
    valid_values = actual_values[actual_values > 0]
    
    data_min = np.min(valid_values)
    data_max = np.max(valid_values)
    
    print(f"数据范围: {data_min:.3f} - {data_max:.3f}")
    
    # 关键修复：使用1%-99%分位数 + 边界
    percentiles = np.linspace(1, 99, n_bins-2)  # 中间的分位点
    bins_interior = np.percentile(valid_values, percentiles)
    
    # 添加最小值和最大值边界
    bins = np.concatenate([[data_min], bins_interior, [data_max]])
    bins = np.unique(bins)[:n_bins]  # 去重并限制数量
    
    print(f"修复后bins: {[f'{x:.2f}' for x in bins]}")
    print(f"覆盖范围: {bins[0]:.2f} - {bins[-1]:.2f}")
    
    return bins
def setup_data(
    use_obs=True,
    use_nwp=False,
    obs_vars=("WN",),
    nwp_vars=(
        "cape", "cin", "rate-cp", "rate-tp", "t2m",
        "tclw", "tcwv", "u", "v"
    ),
    nwp_lags=(0,12),
    target_var="WN",
    batch_size=64,
    past_timesteps=4,
    future_timesteps=20,
    timestep_secs=360,
    nwp_timestep_secs=3600,
    sampler_file=None,
    chunks_file="/work/home/zxb_env01/ldcast/data/split_chunks.pkl.gz",
    sample_shape=(4,4)
):
    target = target_var + "-T"
    predictors_obs = [v + "-O" for v in obs_vars]
    predictors = []
    if use_obs:
        predictors += predictors_obs
    if use_nwp:
        predictors.append("nwp")
    
    variables = {
        target: {
            "sources": [target_var],
            "timesteps": np.arange(1,future_timesteps+1),
        }
    }
    for (var, raw_var) in zip(predictors_obs, obs_vars):
        variables[var] = {
            "sources": [raw_var],
            "timesteps": np.arange(-past_timesteps+1,1)
        }
    nwp_t1 = int(np.ceil(future_timesteps*timestep_secs/nwp_timestep_secs)) + 2
    nwp_range = np.arange(nwp_t1)
    variables["nwp"] = {
        "sources": nwp_vars,
        "timesteps": nwp_range,
        "timestep_secs": nwp_timestep_secs
    }

    # determine which raw variables are needed, then load them
    raw_vars = set.union(
        *(set(variables[v]["sources"]) for v in predictors_obs+[target])
    )
    if use_nwp:
        for raw_var_base in variables["nwp"]["sources"]:
            raw_vars.update(f"{raw_var_base}-{lag}" for lag in nwp_lags)
    raw = {
        var: patches.load_all_patches(
            os.path.join(file_dir, f"/work/home/zxb_env01/ldcast/data/{var}/"), var
        )
        for var in raw_vars
    }

    # Load pregenerated train/valid/test split data.
    # These can be generated with features.split.get_chunks()
    #with gzip.open(os.path.join(file_dir, chunks_file), 'rb') as f:
        #chunks = pickle.load(f)
        
    
    (raw, _) = split.train_valid_test_split(raw, target_var, chunks=None)
    
    transform_rain = lambda: transform.default_rainrate_transform(
        raw["train"]["WN"]["scale"]
    )
    transform_cape = lambda: transform.normalize_threshold(
        log=True,
        threshold=1.0, fill_value=1.0,
        mean=1.530, std=0.859
    )
    transform_rate_tp = lambda: transform.normalize_threshold(
        log=True,
        threshold=1e-5, fill_value=1e-5,
        mean=-3.831, std=0.650
    )
    transform_wind = lambda: transform.normalize(std=9.44)
    
    transforms = {
        "WN-T": transform_rain(),
        "WN-O": transform_rain(),
        "cape": transform_cape(),
        "cin": transform_cape(),
        "rate-tp": transform_rate_tp(),
        "rate-cp": transform_rate_tp(),
        "t2m": transform.normalize(mean=286.069, std=7.323),
        "tclw": transform.normalize_threshold(
            log=True,
            threshold=0.001, fill_value=0.001,
            mean=-1.486, std=0.638
        ),
        "tcwv": transform.normalize(std=17.307),        
        "u": transform_wind(),
        "v": transform_wind()
    }
    transforms["nwp"] = transform.combine([transforms[v] for v in nwp_vars])
    for (var_name, var_data) in variables.items():
        var_data["transform"] = transforms[var_name]
    
    if sampler_file is None:
        sampler_file = {
            "train": "/work/home/zxb_env01/ldcast/cache/sampler_nowcaster_train.pkl",
            "valid": "/work/home/zxb_env01/ldcast/cache/sampler_nowcaster_valid.pkl",
            "test": "/work/home/zxb_env01/ldcast/cache/sampler_nowcaster_test.pkl",
        }
    #bins = np.exp(np.linspace(np.log(10.0), np.log(65.0), 10))
    #bins = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 55.0, 65.0])
    #bins = np.array([0.2, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 55.0, 70.0])
    #bins = auto_generate_bins(raw)
    #bins = auto_generate_bins(raw)
    #bins = improved_auto_generate_bins(raw, n_bins=10)
    # 基于你的数据范围 0.294 - 67.059 的固定bins
    bins = np.array([0.3, 1.5, 3.0, 5.5, 9.0, 14.0, 21.0, 30.0, 42.0, 68.0])
    datamodule = split.DataModule(
        variables, raw, predictors, target, target,
        forecast_raw_vars=nwp_vars,
        interval=timedelta(seconds=timestep_secs),
        batch_size=batch_size, sampling_bins=bins,
        time_range_sampling=(-past_timesteps+1,future_timesteps+1),
        sampler_file=sampler_file,
        sample_shape=sample_shape,
        valid_seed=1234, test_seed=2345,
    )
    
    gc.collect()
    return datamodule
