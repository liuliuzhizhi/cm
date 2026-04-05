from typing import List, Optional, Type, Union, Tuple
import numpy as np
import torch 
import pickle
import tqdm
import matplotlib.pyplot as plt
import matplotlib as mpl
import xarray as xr

from src.sde_model.inference import Inference
from src.data import WindDataset
import src.utils.xarray_utils as xu
from src.utils.transforms import apply_transforms
from src.configuration import Config
from src.utils.spectra import mean_rapsd_numpy
from src.utils.utils import time_to_steps
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


class Experiment():
    
    def __init__(self,
                 config: Config,
                 num_sde_steps: Optional[int]=500) -> None:
        """ Collects methods for data and model loading, inference and plotting. """
        
        self.config = config
        self.samples = {}
        self.num_sde_steps = num_sde_steps
        self.inference = Inference(config)
        self.tb_writer = SummaryWriter(log_dir=self.config.tensorboard_path)


    def prepare_data(self, lazy: Optional[bool]=True) -> None:
        """ Load datasets from file and preprocesses them."""

        self.config.lazy = lazy
        
        self.ccmp_train = WindDataset("train", "CCMP", self.config).ccmp.astype(np.float32)
        self.ccmp_test = WindDataset("test", "CCMP", self.config).ccmp.astype(np.float32)

        self.ecmwf_train = WindDataset("train", "ECMWF", self.config).ecmwf.astype(np.float32)
        self.ecmwf_test = WindDataset("test", "ECMWF", self.config).ecmwf.astype(np.float32)

        self.inference.load_data(training_target=self.ccmp_train,
                       test_target=self.ccmp_test,
                       test_input=self.ecmwf_test)


    def load_model(self, checkpoint_fname: str) -> None:
        """ Load model checkpoint from file. """

        self.inference.load_model(checkpoint_fname=checkpoint_fname)
        
        
    def sample_unconditional(self, show_progress: Optional[bool]=True) -> None:
        """ Generates unconditional samples. """

        self.inference.sample_dimension = (len(self.ccmp_test.latitude.values), len(self.ccmp_test.longitude.values))
    
        self.samples['unconditional'] = self.inference.run(sampler_type='sde',
                                                           num_steps=self.num_sde_steps,
                                                           convert_to_xarray=True,
                                                           inverse_transform=True,
                                                           show_progress=show_progress)

    def sample_bridge(self,
                      noise_times: list,
                      ecmwf_initial_condition: torch.tensor) -> None:
        """ Uses the SDE brige for sampling.

        Args:
            noise_times: list of times to terminate the forward SDE.
            ecmwf_initial_condition: torch tensor containing ECMWF fields
            interpolated to the diffusion model resolution of the shape [batch, channel, height, width]
        """

        for noise_time in noise_times:

            stop_step = time_to_steps(noise_time, self.num_sde_steps)

            results = self.inference.run_bridge(ecmwf_dataloader=ecmwf_initial_condition,
                                                reverse_num_steps=self.num_sde_steps,
                                                forward_num_steps=self.num_sde_steps,
                                                stop_step=stop_step,
                                                convert_to_xarray=True,
                                                inverse_transform=True)

            self.samples[noise_time] = results


    def plot_sample(self) -> None:
        """ Plots a generated and target sample. """

        plt.figure(figsize=(12,4))

        plt.subplot(1,2,1)
        plt.title("Sample (uncond.)")
        plt.imshow(self.samples['unconditional'][0], origin='lower', vmax=0.0002)
        
        plt.subplot(1,2,2)
        plt.title("Target")
        plt.imshow(self.ccmp_test[0], origin='lower', vmax=0.0002)

        plt.show()

    
    def save(self, fname: str) -> None:
        """ Saves dictionary with results to disk. """

        for key in self.samples.keys():
            self.samples[key].load()

        with open(fname, 'wb') as f:
            pickle.dump(self.samples, f)


    def save_netcdf(self, fname: str, key=None) -> None:
        """ Saves a single dictionary entry (xarray dataset) to disk as netcdf. """

        if key is None:
            xu.write_dataset(self.samples['unconditional'].rename("wind"), fname)
        else:
            xu.write_dataset(self.samples[key]['generated'].rename("wind"), fname)
            
            
    def load(self, fname: str) -> None:
        """ Loads saved dictionary from a given file. """

        with open(fname, 'rb') as handle:
            self.samples = pickle.load(handle)


    def compute_spectra(self) -> None:
        """ Computes radially averaged power spectral densities of:
            - the ECMWF data
            - the CCMP target data.
        """
        
        def _speed(data: xr.DataArray) -> np.ndarray:
            u = data[:, 0].values
            v = data[:, 1].values
            return np.sqrt(u ** 2 + v ** 2)

        ecmwf = apply_transforms(self.ecmwf_test, data_ref=self.ecmwf_train, config=self.config).load()
        ccmp = apply_transforms(self.ccmp_test, data_ref=self.ccmp_train, config=self.config).load()

        ecmwf_speed = _speed(ecmwf)
        ccmp_speed = _speed(ccmp)

        self.ecmwf_psd = mean_rapsd_numpy(ecmwf_speed, normalize=True)
        self.ccmp_psd = mean_rapsd_numpy(ccmp_speed, normalize=True)


    def compute_physical_metrics(self, pred: xr.DataArray, target: xr.DataArray) -> dict:
        """Computes divergence RMSE, vorticity RMSE, VCC, and speed RMSE."""

        def _sobel_kernels(device, dtype):
            kx = torch.tensor([[1.0, 0.0, -1.0],
                               [2.0, 0.0, -2.0],
                               [1.0, 0.0, -1.0]], device=device, dtype=dtype) / 8.0
            ky = torch.tensor([[1.0, 2.0, 1.0],
                               [0.0, 0.0, 0.0],
                               [-1.0, -2.0, -1.0]], device=device, dtype=dtype) / 8.0
            return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)

        def _sobel_gradients(field, dx, dy):
            kx, ky = _sobel_kernels(field.device, field.dtype)
            dfdx = F.conv2d(field, kx, padding=1) / dx
            dfdy = F.conv2d(field, ky, padding=1) / dy
            return dfdx, dfdy

        pred_t = torch.tensor(pred.values).float()
        tgt_t = torch.tensor(target.values).float()

        u_pred = pred_t[:, 0:1]
        v_pred = pred_t[:, 1:2]
        u_tgt = tgt_t[:, 0:1]
        v_tgt = tgt_t[:, 1:2]

        if "latitude" in target.coords:
            lat = torch.tensor(target.latitude.values, device=pred_t.device, dtype=pred_t.dtype)
            lat_rad = torch.deg2rad(lat)
            dx_m = (self.config.physical_dy_m * torch.cos(lat_rad)).clamp(min=1.0)
            dx = dx_m.view(1, 1, -1, 1)
        else:
            dx = torch.tensor(self.config.physical_dx_m, device=pred_t.device, dtype=pred_t.dtype)

        du_dx, du_dy = _sobel_gradients(u_pred, dx, self.config.physical_dy_m)
        dv_dx, dv_dy = _sobel_gradients(v_pred, dx, self.config.physical_dy_m)
        du_dx_t, du_dy_t = _sobel_gradients(u_tgt, dx, self.config.physical_dy_m)
        dv_dx_t, dv_dy_t = _sobel_gradients(v_tgt, dx, self.config.physical_dy_m)

        div_pred = du_dx + dv_dy
        div_tgt = du_dx_t + dv_dy_t
        vort_pred = dv_dx - du_dy
        vort_tgt = dv_dx_t - du_dy_t

        div_rmse = torch.sqrt(F.mse_loss(div_pred, div_tgt)).item()
        vort_rmse = torch.sqrt(F.mse_loss(vort_pred, vort_tgt)).item()

        speed_pred = torch.sqrt(u_pred ** 2 + v_pred ** 2 + 1e-12)
        speed_tgt = torch.sqrt(u_tgt ** 2 + v_tgt ** 2 + 1e-12)
        speed_rmse = torch.sqrt(F.mse_loss(speed_pred, speed_tgt)).item()

        # Vector Correlation Coefficient (J.K.E.T.)
        numerator = (u_pred * u_tgt + v_pred * v_tgt).sum(dim=(-3, -2, -1))
        denom = torch.sqrt((u_pred ** 2 + v_pred ** 2).sum(dim=(-3, -2, -1)) *
                           (u_tgt ** 2 + v_tgt ** 2).sum(dim=(-3, -2, -1)) + 1e-12)
        vcc = (numerator / denom).mean().item()

        # Radial power spectrum (wind speed)
        speed_pred_np = speed_pred.squeeze(1).cpu().numpy()
        speed_tgt_np = speed_tgt.squeeze(1).cpu().numpy()
        psd_pred, freq = mean_rapsd_numpy(speed_pred_np, normalize=True)
        psd_tgt, _ = mean_rapsd_numpy(speed_tgt_np, normalize=True)
        psd_rmse = np.sqrt(np.mean((psd_pred - psd_tgt) ** 2))

        return {
            "div_rmse": div_rmse,
            "vort_rmse": vort_rmse,
            "speed_rmse": speed_rmse,
            "vcc": vcc,
            "speed_psd_rmse": psd_rmse,
        }

    def log_metrics(self, metrics: dict, step: int, prefix: str = "eval") -> None:
        for k, v in metrics.items():
            self.tb_writer.add_scalar(f"{prefix}/{k}", v, step)
    

    def plot_spectra(self,
                     freq_min: Optional[float]=None,
                     psd_val: Optional[float]=None,
                     fname: Optional[str]=None) -> None:
        """ Plots the PSDs together with the intersection frequency. """

        self.log_diff = abs(np.log(self.ccmp_psd[0]) - np.log(self.ecmwf_psd[0]))[1:]
        x_min = np.where(self.log_diff==self.log_diff.min())
        if freq_min is not None:
            self.freq_min = freq_min
        else:
            self.freq_min = self.ccmp_psd[1][1:][x_min]

        print(f"PSD intersection at freq={self.freq_min}")

        plt.figure(figsize=(7,5))

        mpl.rcParams['axes.linewidth'] = 1.5
        plt.tick_params(width=1.5)

        plt.subplot(1,1,1)

        plt.plot(self.ccmp_psd[1], self.ccmp_psd[0], label='CCMP', c='k', lw=2)
        plt.plot(self.ecmwf_psd[1], self.ecmwf_psd[0], label='ECMWF',  c='orange', lw=2)

        plt.axvline(x=self.freq_min, c='tab:gray', ls='--', lw=2, label=r'$k^* = $'+f'{self.freq_min[0]:2.4f}')
        if psd_val is not None:
            plt.axhline(y=psd_val, c='tab:gray', ls='-', lw=2, label=r'$\mathrm{PSD}(k^*) = $'+f'{psd_val:2.1e}')

        plt.yscale("log", base=2)
        plt.xscale("log", base=2)
        plt.xlabel(r'Wavenumber')
        plt.ylabel('Power spectral density')
        plt.ylim(2**(-30), 2**(-8))
        plt.legend(frameon=False)

        if fname is not None:
            plt.savefig(fname, format='pdf', bbox_inches='tight')
            print(fname)
        plt.show()





