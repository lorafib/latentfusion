# shape_debug.py
import os
import atexit
import torch
from torch.utils._python_dispatch import TorchDispatchMode

def _summarize(x):
    if isinstance(x, torch.Tensor):
        return {
            "shape": tuple(x.shape),
            "dtype": str(x.dtype).replace("torch.", ""),
            "device": str(x.device),
            "requires_grad": bool(x.requires_grad),
        }
    elif isinstance(x, (list, tuple)):
        return type(x)(_summarize(i) for i in x)
    elif isinstance(x, dict):
        return {k: _summarize(v) for k, v in x.items()}
    return x

class ShapeDebugMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        try:
            return func(*args, **kwargs)
        except Exception as e:
            arg_sum = _summarize(args)
            kw_sum  = _summarize(kwargs)
            print(
                "\n[PyTorch ShapeDebug] Operation failed:",
                getattr(func, "__name__", str(func)),
                "\n  args:", arg_sum,
                "\n  kwargs:", kw_sum,
            )
            raise  # re-raise original exception

_MODE = None

def enable_globally():
    """Enable ShapeDebugMode process-wide."""
    global _MODE
    if _MODE is None:
        _MODE = ShapeDebugMode()
        _MODE.__enter__()
        atexit.register(disable)

def disable():
    global _MODE
    if _MODE is not None:
        _MODE.__exit__(None, None, None)
        _MODE = None

# --- Auto-enable via environment variable ---
if os.getenv("TORCH_SHAPE_DEBUG", "").lower() in ("1", "true", "yes", "on"):
    enable_globally()
