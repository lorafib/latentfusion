from abc import ABC, abstractmethod
from dataclasses import fields
from typing import Generic, TypeVar, Literal

from jaxtyping import Float
from torch import Tensor, nn

from src.dataset.types import BatchedExample, BatchedViews
from src.model.decoder.decoder import DecoderOutput

T_cfg = TypeVar("T_cfg")
T_wrapper = TypeVar("T_wrapper")


class Loss(nn.Module, ABC, Generic[T_cfg, T_wrapper]):
    cfg: T_cfg
    name: str

    def __init__(self, cfg: T_wrapper) -> None:
        super().__init__()
        
        # Extract the configuration from the wrapper.
        (field,) = fields(type(cfg))
        self.cfg = getattr(cfg, field.name)
        self.name = field.name

    @abstractmethod
    def forward(
        self,
        prediction: DecoderOutput,
        batched_views: BatchedViews,
        scene,
        depth_dict: dict,
        global_step: int,
        mode: Literal["context", "target"]
    ) -> Float[Tensor, ""]:
        pass
