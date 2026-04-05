import argparse
from pathlib import Path
import xarray as xr


def _load_var(path: str):
    ds = xr.open_dataset(path, decode_cf=False)
    if "wind" in ds:
        return ds["wind"]
    if "generated" in ds:
        return ds["generated"]
    if "__xarray_dataarray_variable__" in ds:
        return ds["__xarray_dataarray_variable__"]
    # fallback to first data var
    return next(iter(ds.data_vars.values()))


def _time_len(path: str) -> int:
    da = _load_var(path)
    if "time" in da.dims:
        return int(da.sizes["time"])
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_file", type=str, required=True)
    parser.add_argument("--target_file", type=str, required=True)
    parser.add_argument("--ecmwf_file", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./visualization")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--no_cartopy", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_len = _time_len(args.gen_file)
    tgt_len = _time_len(args.target_file)
    ecmwf_len = _time_len(args.ecmwf_file)
    max_len = min(gen_len, tgt_len, ecmwf_len)

    if args.start >= max_len:
        raise ValueError(
            f"start index {args.start} >= available length {max_len} "
            f"(gen={gen_len}, target={tgt_len}, ecmwf={ecmwf_len})"
        )

    count = min(args.count, max_len - args.start)

    for i in range(args.start, args.start + count):
        out_path = out_dir / f"wind_triplet_{i}.png"
        cmd = [
            "python",
            "plot_wind_example.py",
            "--gen_file", args.gen_file,
            "--target_file", args.target_file,
            "--ecmwf_file", args.ecmwf_file,
            "--out", str(out_path),
            "--time_index", str(i),
            "--step", str(args.step),
        ]
        if args.no_cartopy:
            cmd.append("--no_cartopy")

        import subprocess
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
