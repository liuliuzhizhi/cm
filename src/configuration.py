from dataclasses import dataclass, field
from typing import List, Dict
import argparse
import toml
import copy

@dataclass
class DataConfig:
    """ Contains the dataset configuration:
        - data paths
        - file names
        - transforms
    """

    out_path: str = '/data5/wja_sq/downscaling/cm_demo/consistency-climate-downscaling'

    data_path: str = field(init=False)
    results_path: str = field(init=False)
    tensorboard_path: str = field(init=False)
    checkpoint_path: str = field(init=False)
    config_path: str = field(init=False)

    # 合并后的单文件
    ccmp_filename: str = '/data5/wja_sq/downscaling/cm_demo/consistency-climate-downscaling/processed_data/ccmp_1993_2020.nc'
    ecmwf_filename: object = field(default_factory=lambda: (
        'ecmwf_2019.nc',
        'ecmwf_2020.nc',
    ))
    configuration_filename: str = None

    output_filename: str = "generated_wind.nc"
    checkpoint_fname: str = "best"
    mode: str = "train"  # train | test | plot
    plot: bool = False
    no_cartopy: bool = False
    time_index: int = 0
    conditional: bool = False
    sample_times: str = "0.5"
    
    use_mnist: bool = False

    sample_dimension: int = field(default=(160, 240))
    
    transforms: List = field(default_factory= lambda: ['normalize_minus1_to_plus1'])

    epsilon: float = 0.0001

    predict_variable: str = 'wind'

    n_workers: int = 0

    crop_data_latitude: int = field(default=(None, None))
    crop_data_longitude: int = field(default=(None, None))

    use_float16: bool = False


    # Physical-loss configuration (wind field)
    use_physical_loss: bool = False
    physical_source_type: str = 'ccmp'  # 'ecmwf' or 'ccmp'
    physical_weight_strategy: str = 'cosine'
    physical_weight_min: float = 0.2
    physical_weight_max: float = 1.0
    physical_warmup_pct: float = 0.05
    physical_dx_m: float = 0.25 * 111_000.0
    physical_dy_m: float = 0.25 * 111_000.0
    physical_base_weights: Dict = field(default_factory=lambda: {
        "ecmwf": {"div": 1.2, "vort": 0.8, "speed": 1.0},
        "ccmp": {"div": 0.6, "vort": 1.5, "speed": 0.8},
    })
    # Optional grid info (filled at data load time)
    grid_latitudes: object = None
    grid_longitudes: object = None

    lazy: bool = False


    def __post_init__(self):
        self.data_path = self.out_path + '/processed_data'
        self.results_path = self.out_path + '/results'
        self.tensorboard_path = self.out_path + '/tensorboard'
        self.checkpoint_path: str = self.out_path + '/checkpoints'
        self.config_path: str = self.out_path + '/config-files'


@dataclass
class TrainingConfig:
    """ Contains the training configuration:
        - data splits
        - hyperparameters: learning rate, batch size, number of epochs
    """

    train_start: str = "1993-01-01"
    train_end: str = "2016-12-31"
    valid_start: str = "2017-01-01"
    valid_end: str = "2018-12-31"
    test_start: str = "2019-01-01"
    test_end: str = "2020-12-31"

    n_epochs: int = 30

    batch_size: int  = 8

    lr: float = 1e-4

    grad_clip_norm: float = 1

    warmup: float = 3000

    check_val_every_n_epoch: int = 5


@dataclass
class DiffusionConfig:
    """ Contains the diffusion configuration:
        - UNet architechture: number of channels, up and down blocks
        - variance schedule parameters
        - eponential moving average (EMA) decay
    """

    name: str ='test_model_v1'

    network_resolution: int = None
    in_channels: int = 2
    out_channels: int = 2
    channels: tuple = field(default=(32, 64, 128, 256))
    down_block_types: List = field(default=("DownBlock2D",
                                            "DownBlock2D",
                                            "DownBlock2D",
                                            "DownBlock2D"))
    up_block_types: List = field(default=("UpBlock2D",
                                          "UpBlock2D",
                                          "UpBlock2D",
                                          "UpBlock2D",))

    diffusion_model: str = 'consistency' # 've' or 'consistency'

    # SDE
    sigma_max: float = 1000
    sigma_min: float = 1e-2
    sde_conditional: bool = True
    sde_conditioning_downsample: int = 6
    sde_conditioning_blur: int = 0

    # CM
    data_std: float = 0.3
    time_min: float = 0.002
    time_max: float = 50
    clip_output: bool = True

    ema_rate: float = 0.999
    use_ema: bool = False



@dataclass
class Config(DataConfig, TrainingConfig, DiffusionConfig):
    """ Wrapper class that combines the configuration. """
    None


def parse_command_line():
    """ Parses the command line options and overwrites the default configuration. """

    parser = argparse.ArgumentParser()

    parser.add_argument("-rw", "--n_worker",
                        help="Number of worker processes", type=int)

    parser.add_argument("-cf", "--ccmp_filename",
                        help="Filename of the CCMP .nc file", type=str)

    parser.add_argument("-ef", "--ecmwf_filename",
                        help="Filename of the ECMWF .nc file", type=str)

    parser.add_argument("-ts", "--trainig_start", dest="train_start",
                        help="Start date of training data (YYYY-MM-DD)", type=str)

    parser.add_argument("-te", "--trainig_end", dest="train_end",
                        help="End date of training data (YYYY-MM-DD)", type=str)

    parser.add_argument("-vs", "--valid_start",
                        help="Start date of valid data (YYYY-MM-DD)", type=str)

    parser.add_argument("-ve", "--valid_end",
                        help="End date of validation data (YYYY-MM-DD)", type=str)

    parser.add_argument("--test_start",
                        help="Start date of test data (YYYY-MM-DD)", type=str)

    parser.add_argument("--test_end",
                        help="End date of test data (YYYY-MM-DD)", type=str)

    parser.add_argument("-clat", "--crop_data_latitude", nargs='+',
                        help="List of indeces to crop field in latitude dimension", type=int)

    parser.add_argument("-clon", "--crop_data_longitude", nargs='+',
                        help="List of indeces to crop field in longitude dimension", type=int)

    parser.add_argument("-fp", "--use_float_16",
                        help="Convert data to float 16 precision", action='store_true')

    parser.add_argument("-n", "--name",
                        help="The name of the model", type=str)

    parser.add_argument("-dm", "--diffusion_model",
                        help="The name of the model", type=str)

    parser.add_argument("-ep", "--n_epochs",
                        help="Number of training epochs", type=int)

    parser.add_argument("-bs", "--batch_size",
                        help="Training batch size", type=int)

    parser.add_argument("-nr", "--network_resolution",
                        help="Neural network resolution", type=int)

    parser.add_argument("-c", "--channels", nargs='+',
                        help="List of network channels", type=int)

    parser.add_argument("-dbt", "--down_block_types", nargs='+',
                        help="List of network down sampling blocks" , type=str)

    parser.add_argument("-ubt", "--up_block_types", nargs='+',
                        help="List of network up sampling blocks" , type=str)

    parser.add_argument("-sgmin", "--sigma_min",
                        help="Minimum sigma value for stochastic process", type=float)

    parser.add_argument("-sgmax", "--sigma_max",
                        help="Maximum sigma value for stochastic process", type=float)

    parser.add_argument("-wu", "--warmup",
                        help="Number of warmup steps", type=float)

    parser.add_argument("-std", "--standardize",
                        help="Standardize data to zero mean and standard deviation of 1", action='store_true')

    parser.add_argument("-norm", "--normalize",
                        help="Normalize data to [-1, 1]", action='store_true')

    parser.add_argument("-ema", "--use_ema",
                        help="Use EMA model.", action='store_true')

    parser.add_argument("-cp", "--checkpoint_path",
                        help="Path to the model checkpoint .ckpt file", type=str)

    parser.add_argument("-of", "--output_filename",
                        help="Filename of the model output samples file", type=str)

    parser.add_argument("-ns", "--num_sde_steps",
                        help="Number of sde integration steps", type=int)

    parser.add_argument("-nb", "--num_batches",
                        help="Number of batches to sample", type=int)

    parser.add_argument("-op", "--out_path",
                        help="Project root path containing processed_data/, results/, etc.", type=str)

    parser.add_argument("--mode",
                        help="Run mode: train | test | plot", type=str)

    parser.add_argument("--plot",
                        help="Generate wind plot after testing", action='store_true')

    parser.add_argument("--no_cartopy",
                        help="Disable cartopy plotting (no coastline)", action='store_true')

    parser.add_argument("--time_index",
                        help="Time index for plotting", type=int)

    # --output_filename already defined above; keep only one to avoid conflicts

    parser.add_argument("--checkpoint_fname",
                        help="Checkpoint filename (default: best)", type=str)

    parser.add_argument("--conditional",
                        help="Enable conditional inference using ECMWF input", action='store_true')

    parser.add_argument("--sample_times",
                        help="Comma-separated sample times for consistency conditional guidance", type=str)
    parser.add_argument("--sde_conditional",
                        help="Enable conditional training/inference for SDE (VE) model", action='store_true')
    parser.add_argument("--sde_unconditional",
                        help="Disable conditional training/inference for SDE (VE) model", action='store_true')
    parser.add_argument("--sde_conditioning_downsample",
                        help="Downsample factor for SDE conditioning (CCMP -> low-res)", type=int)
    parser.add_argument("--sde_conditioning_blur",
                        help="Optional blur kernel size for conditioning (0 disables)", type=int)

    parser.add_argument("--resume_ckpt",
                        help="Path to checkpoint to resume training from", type=str)

    args = parser.parse_args()

    config = Config()
   
    if args.normalize and 'normalize_minus1_to_plus1' not in config.transforms:
        config.transforms.append('normalize_minus1_to_plus1')

    for arg in vars(args):
        value = getattr(args, arg)
        if value is not None:
            if type(value) == list:
                value = tuple(value)
            setattr(config, arg, value)

    if getattr(args, "sde_unconditional", False):
        config.sde_conditional = False
    if getattr(args, "sde_conditional", False):
        config.sde_conditional = True

    if config.diffusion_model == "ve" and config.sde_conditional:
        config.in_channels = 4
        config.out_channels = 2

    return config