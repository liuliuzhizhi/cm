from dataclasses import asdict
import json
import os
from datetime import datetime
from pathlib import Path
import copy
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import xarray as xr

from src.data import get_dataloaders
from src.configuration import Config
from src.utils.utils import MyProgressBar
from src.consistency_model.inference import ConsistencyInference
from src.sde_model.inference import Inference as SDEInference
from src.utils.wind_plotting import WindPlotter

def save_loss_curves(tensorboard_dir: str, out_dir: Path):
    """Save loss curves from TensorBoard events to PNG files."""
    try:
        from glob import glob
        from tensorboard.backend.event_processing import event_accumulator
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] Could not import TensorBoard/matplotlib for loss plot: {exc}")
        return

    events = sorted(glob(str(Path(tensorboard_dir) / "**" / "events.out.tfevents.*"), recursive=True))
    if not events:
        print("[WARN] No TensorBoard event files found for loss plot.")
        return

    event_file = events[-1]
    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()

    def plot_pair(tag_a, tag_b, title, out_name):
        plt.figure(figsize=(8, 5))
        for t in (tag_a, tag_b):
            if t in ea.Tags().get("scalars", []):
                steps = [e.step for e in ea.Scalars(t)]
                vals = [e.value for e in ea.Scalars(t)]
                plt.plot(steps, vals, label=t)
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.title(title)
        plt.legend()
        out_file = out_dir / out_name
        plt.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Saved loss curve: {out_file}")

    plot_pair("train_loss", "val_loss", "Train vs Val Loss", "loss_train_val.png")
    plot_pair("phys_loss", "val_phys_loss", "Phys Loss vs Val Phys Loss", "loss_phys.png")


def auto_visualize_after_training(config: Config, checkpoint_file: str):
    """Auto-generate loss plots and wind field images after training."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    vis_root = Path(config.out_path) / "visualization" / ts
    train_dir = vis_root / "train"
    infer_dir = vis_root / "inference"
    train_dir.mkdir(parents=True, exist_ok=True)
    infer_dir.mkdir(parents=True, exist_ok=True)

    save_loss_curves(config.tensorboard_path, train_dir)

    # avoid cartopy download issues by default
    os.environ["WIND_PLOT_NO_CARTOPY"] = "1"

    # load CCMP/ECMWF
    def _resolve_path(data_path, filename):
        if os.path.isabs(filename):
            return filename
        return data_path + '/' + filename

    ccmp_files = config.ccmp_filename
    if isinstance(ccmp_files, (list, tuple)):
        ccmp_paths = [_resolve_path(config.data_path, f) for f in ccmp_files]
        ccmp_ds = xr.open_mfdataset(ccmp_paths, combine="by_coords")
    else:
        ccmp_ds = xr.open_dataset(_resolve_path(config.data_path, ccmp_files))
    ccmp = ccmp_ds[config.predict_variable]

    ecmwf = None
    try:
        ecmwf_files = config.ecmwf_filename
        if isinstance(ecmwf_files, (list, tuple)):
            ecmwf_paths = [_resolve_path(config.data_path, f) for f in ecmwf_files]
            ecmwf_ds = xr.open_mfdataset(ecmwf_paths, combine="by_coords")
        else:
            ecmwf_ds = xr.open_dataset(_resolve_path(config.data_path, ecmwf_files))
        ecmwf = ecmwf_ds[config.predict_variable]
    except Exception as exc:
        print(f"[WARN] ECMWF not available for visualization: {exc}")

    # prepare inference config
    cfg = copy.deepcopy(config)
    cfg.sample_dimension = (len(ccmp.latitude), len(ccmp.longitude))
    cfg.batch_size = 1
    cfg.num_batches = 10
    cfg.checkpoint_path = str(Path(checkpoint_file).parent)

    if cfg.diffusion_model == 'consistency':
        inf = ConsistencyInference(cfg)
        inf.load_model(Path(checkpoint_file).name)
        inf.training_target = ccmp
        inf.test_input = ccmp
        samples = inf.run(convert_to_xarray=True, inverse_transform=True,
                          steps=10, use_ema=cfg.use_ema)
        generated = samples["generated"]
    else:
        inf = SDEInference(cfg)
        inf.load_model(Path(checkpoint_file).name)
        inf.training_target = ccmp
        inf.test_input = ccmp
        if getattr(cfg, "sde_conditional", False):
            ccmp_tensor = torch.from_numpy(ccmp.values).float()
            ccmp_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(ccmp_tensor),
                batch_size=1,
                shuffle=False,
            )
            results = inf.run_bridge(
                ecmwf_dataloader=ccmp_loader,
                reverse_num_steps=200,
                forward_num_steps=200,
                num_batches=10,
                convert_to_xarray=True,
                inverse_transform=True,
            )
            generated = results["generated"]
        else:
            generated = inf.run(convert_to_xarray=True, inverse_transform=True, num_batches=10)

    # save generated nc
    gen_path = infer_dir / "generated_wind.nc"
    generated.to_netcdf(gen_path)

    plotter = WindPlotter()
    count = min(cfg.num_batches, 10)
    for i in range(count):
        fig, _ = plotter.plot_triplet(
            gen=generated.isel(time=i),
            target=ccmp.isel(time=i),
            ecmwf=ecmwf.isel(time=i) if ecmwf is not None else ccmp.isel(time=i),
        )
        fig_path = infer_dir / f"wind_triplet_{i}.png"
        fig.savefig(fig_path, dpi=200)
        print(f"[INFO] Saved: {fig_path}")


def training(config: Config,
             model: pl.LightningModule,
             verbose=True,
             resume_ckpt_path=None):
    """ Main training function.

    Args:
        config: Configuration containing hyperparameters and file paths
        model: The diffusion model to be trained
        verbose: Prints the trainig configuration
        resume_ckpt_path: Resumes training from a saved model checkpoint if provided.
    """

    pl.seed_everything(42, workers=True)

    # Always record config for reproducibility
    print(f'saving checkpoints at: {config.checkpoint_path}')
    cfg_json = json.dumps(asdict(config), sort_keys=False, indent=4)
    print(cfg_json)
    try:
        cfg_dir = Path(config.out_path) / "config-logs"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cfg_dir / f"config_{config.date_time}.json"
        cfg_path.write_text(cfg_json)
        print(f"[INFO] Saved config: {cfg_path}")
    except Exception as exc:
        print(f"[WARN] Failed to save config json: {exc}")

    # save model checkpoints to disk
    checkpoints = ModelCheckpoint(
                    dirpath=config.checkpoint_path, 
                    save_top_k=2, 
                    monitor="val_loss")
    callbacks = [checkpoints]
    # Early stopping on validation loss
    callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=10))

    # custom progress bar
    progressbar = MyProgressBar()
    callbacks.append(progressbar)

    # Log training statistics to Tensorboard
    tb_logger = TensorBoardLogger(config.tensorboard_path,
                                  name=config.name,
                                  default_hp_metric=False,
                                  version=config.date_time)
    model.config.tensorboard_path = config.tensorboard_path

    # Initialize trainer instance
    trainer = pl.Trainer(max_epochs=config.n_epochs,
                         callbacks=callbacks,
                         deterministic=False,
                         check_val_every_n_epoch=config.check_val_every_n_epoch,
                         gradient_clip_val=config.grad_clip_norm,
                         logger=tb_logger)

    # Get dataloaders
    dataloaders = get_dataloaders(config,
                                  n_workers=config.n_workers,
                                  use_mnist=config.use_mnist)


    # Train the diffusion model
    trainer.fit(model,
                train_dataloaders=dataloaders['train'],
                val_dataloaders=dataloaders['val'],
                ckpt_path=resume_ckpt_path) 

    # Save best performing model
    best_ckpt = f"{config.checkpoint_path}/best_{config.diffusion_model}_model.ckpt"
    trainer.save_checkpoint(best_ckpt)

    # Auto-visualization after training
    auto_visualize_after_training(config, best_ckpt)

    return None
