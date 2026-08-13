from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Type, TypeVar

from dacite import Config, from_dict
from omegaconf import DictConfig, OmegaConf

from .dataset import DatasetCfgWrapper
from .dataset.data_module import DataLoaderCfg
from .loss import LossCfgWrapper
from .model.model import DecoderCfg
from .model.model import EncoderCfg
from .model.model_wrapper import OptimizerCfg, TestCfg, TrainCfg


@dataclass
class CheckpointingCfg:
    load: Optional[str]  # Not a path, since it could be something like wandb://...
    every_n_train_steps: int
    save_top_k: int
    save_weights_only: bool
    from_pretrained: Optional[Path]


@dataclass
class ModelCfg:
    decoder: DecoderCfg
    encoder: EncoderCfg


@dataclass
class TrainerCfg:
    max_steps: int
    val_check_interval: int | float | None
    gradient_clip_val: int | float | None
    num_nodes: int = 1
    accumulate_grad_batches: int = 1
    precision: Literal["32", "16-mixed", "bf16-mixed"] = "32"


@dataclass
class RootCfg:
    wandb: dict
    mode: Literal["train", "test"]
    dataset: list[DatasetCfgWrapper]
    data_loader: DataLoaderCfg
    model: ModelCfg
    optimizer: OptimizerCfg
    checkpointing: CheckpointingCfg
    trainer: TrainerCfg
    loss: list[LossCfgWrapper]
    test: TestCfg
    train: TrainCfg
    seed: int


TYPE_HOOKS = {
    Path: Path,
}


T = TypeVar("T")


# Config keys that were renamed. dacite runs non-strict, so a stale key is
# dropped without complaint and the field silently falls back to its dataset
# default - which for input_image_shape meant evaluating at a resolution the
# checkpoint never saw and quietly distorting the predicted vertical FoV.
# Warn loudly instead; the run still proceeds on the defaults.
RENAMED_CONFIG_KEYS = {
    "input_image_shape": "input_height_range",
}


def _warn_about_renamed_keys(container, path: str = "") -> None:
    if isinstance(container, dict):
        for key, value in container.items():
            if key in RENAMED_CONFIG_KEYS:
                where = f"{path}.{key}" if path else key
                print(
                    f"WARNING: config key '{where}' was renamed to "
                    f"'{RENAMED_CONFIG_KEYS[key]}'. It is being IGNORED and the "
                    f"dataset default is used instead. Update the config to keep "
                    f"the intended value ({value!r})."
                )
            _warn_about_renamed_keys(value, f"{path}.{key}" if path else str(key))
    elif isinstance(container, list):
        for i, value in enumerate(container):
            _warn_about_renamed_keys(value, f"{path}[{i}]")


def load_typed_config(
    cfg: DictConfig,
    data_class: Type[T],
    extra_type_hooks: dict = {},
) -> T:
    container = OmegaConf.to_container(cfg)
    _warn_about_renamed_keys(container)
    return from_dict(
        data_class,
        container,
        config=Config(type_hooks={**TYPE_HOOKS, **extra_type_hooks}),
    )


def separate_loss_cfg_wrappers(joined: dict) -> list[LossCfgWrapper]:
    # The dummy allows the union to be converted.
    @dataclass
    class Dummy:
        dummy: LossCfgWrapper

    return [
        load_typed_config(DictConfig({"dummy": {k: v}}), Dummy).dummy
        for k, v in joined.items()
    ]


def separate_dataset_cfg_wrappers(joined: dict) -> list[DatasetCfgWrapper]:
    # The dummy allows the union to be converted.
    @dataclass
    class Dummy:
        dummy: DatasetCfgWrapper

    for k, v in joined.items(): print(k, v)
    return [
        load_typed_config(DictConfig({"dummy": {k: v}}), Dummy).dummy
        for k, v in joined.items()
    ]


def load_typed_root_config(cfg: DictConfig) -> RootCfg:
    return load_typed_config(
        cfg,
        RootCfg,
        {list[LossCfgWrapper]: separate_loss_cfg_wrappers,
         list[DatasetCfgWrapper]: separate_dataset_cfg_wrappers},
    )
