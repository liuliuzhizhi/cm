import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except Exception:
    ccrs = None
    cfeature = None
    HAS_CARTOPY = False

if os.environ.get("WIND_PLOT_NO_CARTOPY", "0") == "1":
    HAS_CARTOPY = False


class WindPlotter:
    """Wind field visualization with speed shading + quiver arrows."""

    def __init__(self, projection=None):
        if HAS_CARTOPY:
            self.projection = projection or ccrs.PlateCarree()
        else:
            self.projection = None

    @staticmethod
    def _wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.sqrt(u ** 2 + v ** 2)

    def plot_wind(self,
                  data: xr.DataArray,
                  ax: plt.Axes,
                  title: str = "",
                  vmin: float = 0.0,
                  vmax: float = 20.0,
                  step: int = 8,
                  cmap: str = "magma"):
        """
        data: xarray DataArray with dims (time, channel, lat, lon) or (channel, lat, lon)
        """
        if "time" in data.dims:
            data = data.isel(time=0)

        u = data.sel(channel=0).values
        v = data.sel(channel=1).values
        lats = data.latitude.values
        lons = data.longitude.values

        speed = self._wind_speed(u, v)

        ax.set_title(title)

        if HAS_CARTOPY:
            ax.coastlines(resolution="110m", linewidth=0.5)
            ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=0)
            im = ax.pcolormesh(lons, lats, speed, transform=ccrs.PlateCarree(),
                               cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
            q = ax.quiver(lons[::step], lats[::step],
                          u[::step, ::step], v[::step, ::step],
                          transform=ccrs.PlateCarree(),
                          color="white", scale=180, alpha=0.7, linewidth=0.3)
        else:
            im = ax.pcolormesh(lons, lats, speed,
                               cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
            q = ax.quiver(lons[::step], lats[::step],
                          u[::step, ::step], v[::step, ::step],
                          color="white", scale=180, alpha=0.7, linewidth=0.3)

        return im, q

    def plot_triplet(self,
                     gen: xr.DataArray,
                     target: xr.DataArray,
                     ecmwf: xr.DataArray,
                     titles: tuple = ("Generated", "Target (CCMP)", "ECMWF"),
                     vmin: float = 0.0,
                     vmax: float = 20.0,
                     step: int = 8,
                     cmap: str = "magma"):
        """Plot generated vs target vs ECMWF in a single row."""
        if HAS_CARTOPY and self.projection is not None:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4),
                                     subplot_kw={"projection": self.projection},
                                     constrained_layout=True)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

        ims = []
        for ax, data, title in zip(axes, [gen, target, ecmwf], titles):
            im, _ = self.plot_wind(data, ax, title=title, vmin=vmin, vmax=vmax, step=step, cmap=cmap)
            ims.append(im)

        fig.colorbar(ims[0], ax=axes, orientation="vertical", shrink=0.8,
                     label="Wind speed [m/s]")
        return fig, axes
