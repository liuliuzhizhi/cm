import os
import xarray as xr
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from src.configuration import parse_command_line
from src.sde_model.inference import Inference as SDEInference
from src.consistency_model.inference import ConsistencyInference as CMInference
from src.utils.transforms import apply_transforms


def _make_condition_array(arr, factor: int, blur_k: int):
    x = torch.from_numpy(arr).float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    b, c, h, w = x.shape
    factor = max(1, int(factor))
    h_lr = max(1, h // factor)
    w_lr = max(1, w // factor)
    if blur_k and blur_k > 1:
        pad = blur_k // 2
        x = F.avg_pool2d(x, kernel_size=blur_k, stride=1, padding=pad)
    lr = F.interpolate(x, size=(h_lr, w_lr), mode="bilinear", align_corners=False)
    cond = F.interpolate(lr, size=(h, w), mode="bilinear", align_corners=False)
    return cond.squeeze(0).numpy()


def main():
    """Command line interface for generating samples."""

    config = parse_command_line()
    # honor out_path-derived checkpoint_path; do not override here
    config.sample_dimension = [160, 240]

    if config.diffusion_model == 've':
        inf = SDEInference(config)
    elif config.diffusion_model == 'consistency':
        inf = CMInference(config)
    else:
        raise ValueError("diffusion_model must be 've' or 'consistency'")

    def _resolve_path(data_path, filename):
        if os.path.isabs(filename):
            return filename
        return data_path + '/' + filename

    # Load CCMP target for inverse transform and coords
    ccmp_files = config.ccmp_filename
    if isinstance(ccmp_files, (list, tuple)):
        ccmp_path = [_resolve_path(config.data_path, f) for f in ccmp_files]
        ds = xr.open_mfdataset(ccmp_path, combine="by_coords")
    else:
        ds = xr.open_dataset(_resolve_path(config.data_path, ccmp_files))

    if config.predict_variable in ds:
        ccmp = ds[config.predict_variable]
    elif "wind" in ds:
        ccmp = ds["wind"]
        config.predict_variable = "wind"
    else:
        var_name = list(ds.data_vars)[0]
        ccmp = ds[var_name]
        config.predict_variable = var_name

    ccmp_train_ref = ccmp.sel(time=slice(str(config.train_start), str(config.train_end)))

    # training reference for inverse transform
    inf.training_target = ccmp
    ckpt_name = config.checkpoint_fname or f'best_{config.diffusion_model}_model.ckpt'
    inf.load_model(checkpoint_fname=ckpt_name)

    # Unconditional inference
    def _timestamp():
        import datetime
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    ts = _timestamp()
    out_root = Path(config.out_path) / "visualization" / f"sample_{ts}"
    out_root.mkdir(parents=True, exist_ok=True)

    if not config.conditional:
        if config.diffusion_model == "ve" and getattr(config, "sde_conditional", False):
            raise ValueError("SDE model is conditional; run with --conditional.")
        samples = inf.run(convert_to_xarray=True, inverse_transform=True)
        out_nc = out_root / f"generated_uncond_{config.diffusion_model}_{ts}.nc"
        if isinstance(samples, dict):
            samples["generated"].to_netcdf(out_nc)
        else:
            samples.to_netcdf(out_nc)
        print(out_nc)
        return

    # Conditional inference using ECMWF as input
    ecmwf_files = config.ecmwf_filename
    if isinstance(ecmwf_files, (list, tuple)):
        ecmwf_path = [_resolve_path(config.data_path, f) for f in ecmwf_files]
        ecmwf_ds = xr.open_mfdataset(ecmwf_path, combine="by_coords", decode_cf=False)
    else:
        ecmwf_ds = xr.open_dataset(_resolve_path(config.data_path, ecmwf_files), decode_cf=False)

    if config.predict_variable in ecmwf_ds:
        ecmwf = ecmwf_ds[config.predict_variable]
    elif "wind" in ecmwf_ds:
        ecmwf = ecmwf_ds["wind"]
    else:
        ecmwf = ecmwf_ds[list(ecmwf_ds.data_vars)[0]]
    # test mode: use only first 10 time steps to speed up
    ecmwf = ecmwf.isel(time=slice(0, 10))

    # Normalize ECMWF with training CCMP reference (must match training transforms)
    ecmwf_norm = apply_transforms(ecmwf, ccmp_train_ref, config)

    # Match training-time conditioning: low-pass/downsample on normalized field
    cond_arr = _make_condition_array(
        ecmwf_norm.values,
        factor=getattr(config, "sde_conditioning_downsample", 6),
        blur_k=getattr(config, "sde_conditioning_blur", 0),
    )
    ecmwf_cond = ecmwf_norm.copy(deep=True)
    ecmwf_cond.values = cond_arr

    # keep raw coords for output
    inf.test_input = ecmwf

    if config.diffusion_model == 've':
        num_steps = getattr(config, "num_sde_steps", None) or 100
        ecmwf_tensor = torch.from_numpy(ecmwf_cond.values).float()
        ecmwf_loader = DataLoader(TensorDataset(ecmwf_tensor), batch_size=1, shuffle=False)
        results = inf.run_bridge(
            ecmwf_dataloader=ecmwf_loader,
            reverse_num_steps=num_steps,
            forward_num_steps=num_steps,
            num_batches=1,
            convert_to_xarray=True,
            inverse_transform=True
        )
        gen = results["generated"]
        out_nc = out_root / f"generated_cond_ve_{ts}.nc"
        gen.to_netcdf(out_nc)
        print(out_nc)
    else:
        sample_times = [float(t) for t in config.sample_times.split(",") if t.strip()]
        ecmwf_norm_slice = ecmwf_cond.isel(time=config.time_index)
        results = inf.run_stroke_guidance(
            ecmwf_dataloader=[ecmwf_norm_slice],
            sample_times=sample_times,
            convert_to_xarray=True,
            inverse_transform=True,
            steps=1,
            use_ema=config.use_ema
        )
        gen = results["generated"]
        out_nc = out_root / f"generated_cond_consistency_{ts}.nc"
        gen.to_netcdf(out_nc)
        print(out_nc)


if __name__ == "__main__":
    main()
