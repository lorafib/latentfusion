print("import...")
import os
from pathlib import Path
print("...")
import torch
import hydra
import wandb
import random

print("...")
from colorama import Fore
from jaxtyping import install_import_hook

print("...")
from lightning.pytorch import Trainer

print("...")
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment
from lightning.pytorch.strategies import DeepSpeedStrategy
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
import logging
logging.getLogger('PIL').setLevel(logging.WARNING)

print("...")
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model.model import get_model
from src.model.utils import strip_prefix, fuzzy_load_state_dict
from src.misc.weight_modify import checkpoint_filter_fn

import src.shape_debug

import warnings
warnings.filterwarnings("ignore")
print("...done")

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    # from src.model.decoder import get_decoder
    # from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


def configure_deterministic_eval(seed: int) -> None:
    """Set every RNG that can be seeded at start-up, and report what was set.
    """
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    seeded = ["random", "numpy", "torch", "torch.cuda"]

    # Open3D keeps its own global RNG, used by its samplers/reconstruction paths
    # (for example the Poisson reconstruction in the SDF eval).
    try:
        import open3d as o3d

        o3d.utility.random.seed(seed)
        seeded.append("open3d")
    except Exception as exc:
        print(f"deterministic eval: could not seed open3d: {exc}")

    print(f"deterministic eval: seed={seed} seeded={', '.join(seeded)}")

    # These two can only be set before the process/CUDA context starts, so they
    # come from the job scripts. Warn loudly rather than pretending otherwise.
    for var, expected in (("PYTHONHASHSEED", "0"), ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")):
        value = os.environ.get(var)
        if value is None:
            print(
                f"deterministic eval: WARNING {var} is not set; "
                f"export {var}={expected} before starting python for a "
                "reproducible run"
            )
        else:
            print(f"deterministic eval: {var}={value}")

    # `warn_only=True` keeps ops without a deterministic implementation running
    # instead of raising, so bitwise reproducibility is not guaranteed.
    print(
        "deterministic eval: torch.use_deterministic_algorithms(warn_only=True); "
        "non-deterministic kernels are allowed to run"
    )


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    if cfg.mode == "test" and os.environ.get("FUS3D_DETERMINISTIC_EVAL", "0") == "1":
        configure_deterministic_eval(cfg.seed)
    
    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    # Hydra does not expand shell variables, so a `hydra.run.dir` that still contains
    # one (`$TMPDIR/experiments/...`, as written by gen_slurm_jobs.py into the generated
    # job configs) is used verbatim and silently produces a literal `$TMPDIR` dir.
    if "$" in str(output_dir):
        raise ValueError(
            f"hydra.run.dir contains an unexpanded shell variable: {output_dir}\n"
            "Hydra used this path verbatim and has already created it - delete that "
            "directory. Either launch through the generated run.job (it runs "
            "`sed -i \"s|$TMPDIR|<value>|g\"` on the job config first), or set "
            "hydra.run.dir to a real path or an ${oc.env:VAR} interpolation."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))
    
    cfg.train.output_path = output_dir
    cfg.test.output_path = output_dir
    
    # Set up logging with wandb.
    callbacks = []
    print("wand mode", cfg_dict.wandb.mode)
    if cfg_dict.wandb.mode != "disabled":
        logger = WandbLogger(
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
        )
        callbacks.append(LearningRateMonitor("step", True))
        
        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()
    
    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            save_weights_only=cfg.checkpointing.save_weights_only,
            monitor="info/global_step",
            mode="max",
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = '_'
    
    # Prepare the checkpoint for loading.
    checkpoint_path = update_checkpoint_path(output_dir / "checkpoints", cfg.checkpointing.load, cfg.wandb)
    
    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()
    
    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        # num_sanity_val_steps=0,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy=(
            "ddp_find_unused_parameters_true"
            if torch.cuda.device_count() > 1
            else "auto"
        ),
        # strategy="deepspeed_stage_1",
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=False,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        precision=cfg.trainer.precision,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        # plugins=[SLURMEnvironment(requeue_signal=signal.SIGUSR1)],  # Uncomment for SLURM auto resubmission.
        inference_mode=False if (cfg.mode == "test" and cfg.test.align_pose) else True,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)
    
    model = get_model(cfg.model.encoder, cfg.model.decoder)
    
    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        model,
        get_losses(cfg.loss),
        step_tracker
    )
    
    if not cfg.checkpointing.from_pretrained is None:
        print( "Load weights from checkpoint", cfg.checkpointing.from_pretrained )
        ckpt = torch.load(cfg.checkpointing.from_pretrained, map_location="cpu")
        state_dict = ckpt["state_dict"]
        # state_dict = strip_prefix(state_dict=state_dict, prefix="model.")
     
        fuzzy_load_state_dict(model_wrapper, state_dict)
     
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )
    
    if cfg.mode == "train":
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    else:
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    train()
