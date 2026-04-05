from typing import List, Optional, Type, Union, Tuple, Iterable

import torch 
import torch.nn.functional as F
import xarray as xr
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from dataclasses import dataclass

from src.utils.transforms import apply_transforms

def get_dataloaders(config,
                    n_workers=1,
                    use_mnist=False,
                    ):
    if use_mnist:
        train_dataset = MNISTDataset(config, train=True)
        val_dataset   = MNISTDataset(config, train=False)
    else:
        train_dataset = WindDataset("train", "CCMP", config)
        val_dataset   = WindDataset("valid", "CCMP", config)

    dataloaders = {}
    dataloaders['train'] = DataLoader(train_dataset,
                                      batch_size=config.batch_size,
                                      shuffle=True,
                                      num_workers=n_workers)
    dataloaders['val']   = DataLoader(val_dataset,
                                      batch_size=config.batch_size,
                                      shuffle=False,
                                      num_workers=n_workers)
    return dataloaders


class WindDataset(torch.utils.data.Dataset):

    def __init__(self,
                 stage: str,
                 dataset_name: str,
                 config: dataclass,
                 epsilon: Optional[float] = 0.0001,
                 transform_ecmwf_with_ccmp_reference: Optional[bool] = False):

        self.stage = stage
        self.config = config
        self.transforms = config.transforms
        self.epsilon = epsilon
        self.transform_ecmwf_with_ccmp_reference = transform_ecmwf_with_ccmp_reference

        self.ccmp = None
        self.ccmp_reference = None
        self.ecmwf = None
        self.data = None

        if config.lazy:
            self.cache = False
            self.chunks = {'time': 4}
        else:
            self.cache = True
            self.chunks = None

        assert stage in ['train', 'valid', 'test', 'proj'], \
            "stage needs to be train, valid or test"

        self.splits = {
            "train": [str(config.train_start), str(config.train_end)],
            "valid": [str(config.valid_start), str(config.valid_end)],
            "test":  [str(config.test_start),  str(config.test_end)],
            "proj":  ['2015', '2050'],
        }

        assert dataset_name in ['ECMWF', 'CCMP'], \
            f"Dataset name {dataset_name} not supported"

        if dataset_name == "CCMP":
            self.prepare_ccmp_data()
        elif dataset_name == "ECMWF":
            self.prepare_ecmwf_data()

    def _resolve_path(self, fname: str) -> str:
        if Path(fname).is_absolute():
            return str(fname)
        return self.config.data_path + '/' + fname

    def _open_dataset(self, filename):
        import glob
        if isinstance(filename, str) and ('*' in filename or '?' in filename):
            file_list = sorted(glob.glob(filename))
            assert len(file_list) > 0, f"没有找到匹配的文件: {filename}"
            print(f"找到 {len(file_list)} 个文件")
            return xr.open_mfdataset(file_list, combine='by_coords',
                                     cache=self.cache, chunks=self.chunks,
                                     parallel=False,lock=False,)
        elif isinstance(filename, (list, tuple)):
            file_list = [self._resolve_path(f) for f in filename]
            return xr.open_mfdataset(file_list, combine='by_coords',
                                     cache=self.cache, chunks=self.chunks,
                                     parallel=False,lock=False,)
        return xr.open_dataset(self._resolve_path(filename),
                                cache=self.cache, chunks=self.chunks)

    def load_data(self, filename, is_reference=False):
        target = self._open_dataset(filename)

        if self.config.predict_variable in target.variables:
            target = target[self.config.predict_variable]
        elif "wind" in target.variables:
            self.config.predict_variable = "wind"
            target = target["wind"]
        elif ("uwnd" in target.variables) and ("vwnd" in target.variables):
            u = target["uwnd"]
            v = target["vwnd"]
            target = xr.concat([u, v], dim="channel")
            target = target.assign_coords(channel=[0, 1])
            target.name = "wind"
            self.config.predict_variable = "wind"
        else:
            assert len(list(target.keys())) <= 1, \
                "more than one variable detected in target dataset."
            var_name = list(target.keys())[0]
            self.config.predict_variable = var_name
            target = target[var_name]

        if self.config.grid_latitudes is None and "latitude" in target.coords:
            self.config.grid_latitudes = target.latitude.values
        if self.config.grid_longitudes is None and "longitude" in target.coords:
            self.config.grid_longitudes = target.longitude.values

        if is_reference:
            target = target.sel(time=slice(self.splits['train'][0],
                                           self.splits['train'][1]))
        else:
            target = target.sel(time=slice(self.splits[self.stage][0],
                                           self.splits[self.stage][1]))

        if self.config.crop_data_latitude != (None, None):
            target = target.isel(latitude=slice(*self.config.crop_data_latitude))
        if self.config.crop_data_longitude != (None, None):
            target = target.isel(longitude=slice(*self.config.crop_data_longitude))

        if self.config.use_float16:
            target = target.astype(np.float16)

        target = target.where(np.isfinite(target), 0.0)
        return target

    def prepare_ccmp_data(self):
        self.ccmp           = self.load_data(self.config.ccmp_filename)
        self.ccmp_reference = self.load_data(self.config.ccmp_filename,
                                             is_reference=True)
        self.num_samples    = len(self.ccmp.time.values)
        self.data           = apply_transforms(self.ccmp,
                                               self.ccmp_reference,
                                               self.config)

    def prepare_ecmwf_data(self):
        self.ecmwf = self.load_data(self.config.ecmwf_filename)
        if self.transform_ecmwf_with_ccmp_reference:
            ecmwf_reference = self.load_data(self.config.ccmp_filename,
                                             is_reference=True)
        else:
            ecmwf_reference = self.load_data(self.config.ecmwf_filename,
                                             is_reference=True)
        self.num_samples = len(self.ecmwf.time.values)
        self.data        = apply_transforms(self.ecmwf, ecmwf_reference,
                                            self.config)
        # ECMWF 没有 nobs，ocean_mask 不适用

    def __getitem__(self, index):
        y = torch.from_numpy(self.data.isel(time=index).values).float()
        if y.ndim == 2:
            y = y.unsqueeze(0)

        if self.config.diffusion_model == "ve" and self.config.sde_conditional:
            cond = self._make_condition(y)
            return y, cond

        return y

    def _make_condition(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim != 3:
            raise ValueError(f"Expected (C,H,W) tensor, got {y.shape}")
        _, h, w = y.shape
        factor = max(1, int(self.config.sde_conditioning_downsample))
        h_lr   = max(1, h // factor)
        w_lr   = max(1, w // factor)

        y_b    = y.unsqueeze(0)
        blur_k = int(self.config.sde_conditioning_blur) \
                 if self.config.sde_conditioning_blur else 0
        if blur_k and blur_k > 1:
            pad  = blur_k // 2
            y_b  = F.avg_pool2d(y_b, kernel_size=blur_k, stride=1, padding=pad)

        lr   = F.interpolate(y_b, size=(h_lr, w_lr),
                             mode="bilinear", align_corners=False)
        cond = F.interpolate(lr,  size=(h, w),
                             mode="bilinear", align_corners=False)
        return cond.squeeze(0)

    def __len__(self):
        return self.num_samples
