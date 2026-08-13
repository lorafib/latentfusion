import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import time
from typing import Any

import numpy as np
import torch


class Benchmarker:
    def __init__(self):
        self.execution_times = defaultdict(list)
        self.allocated_memory = defaultdict(list)
        self.misc_resources = defaultdict(list)

    @contextmanager
    def time(self, tag: str, num_calls: int = 1):
        try:
            start_time = time()
            yield
        finally:
            end_time = time()
            for _ in range(num_calls):
                self.execution_times[tag].append((end_time - start_time) / num_calls)

    def dump(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as f:
            json.dump(self._with_means(self.execution_times), f)

    def record_allocated_memory(self, tag: str = "allocated_bytes.all.current") -> int:
        memory_stats = torch.cuda.memory_stats()
        allocated_bytes = memory_stats["allocated_bytes.all.current"]
        self.allocated_memory[tag].append(allocated_bytes)
        return allocated_bytes

    def dump_peak_memory(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as f:
            json.dump(torch.cuda.memory_stats()["allocated_bytes.all.peak"], f)

    def dump_allocated_memory(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as f:
            json.dump(self._with_means(self.allocated_memory), f)

    def record_resource(self, tag: str, value: Any) -> None:
        self.misc_resources[tag].append(self._json_serializable(value))

    def dump_resources(self, path: Path) -> None:
        self.dump_misc_resources(path)

    def dump_misc_resources(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as f:
            json.dump(self._with_means(self.misc_resources), f)

    def summarize(self) -> None:
        for tag, times in self.execution_times.items():
            print(f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call")
        for tag, allocated_bytes in self.allocated_memory.items():
            allocated_gb = np.array(allocated_bytes, dtype=np.float64) / (1024**3)
            print(
                f"{tag}: {len(allocated_bytes)} memory samples, "
                f"current {allocated_gb[-1]} GiB, peak {allocated_gb.max()} GiB"
            )
        for tag, values in self.misc_resources.items():
            print(f"{tag}: {len(values)} resource samples, latest {values[-1]}")

    def _json_serializable(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return value.item()
            return value.detach().cpu().tolist()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {
                self._json_serializable(key): self._json_serializable(val)
                for key, val in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._json_serializable(item) for item in value]
        return value

    def _with_means(self, values_by_tag: dict[str, list[Any]]) -> dict[str, Any]:
        output = dict(values_by_tag)
        for tag, values in values_by_tag.items():
            mean = self._mean(values)
            if mean is not None:
                output[f"{tag}_mean"] = mean
        return output

    def _mean(self, values: list[Any]) -> Any | None:
        if len(values) == 0:
            return None
        try:
            return np.asarray(values, dtype=np.float64).mean(axis=0).tolist()
        except (TypeError, ValueError):
            return None
