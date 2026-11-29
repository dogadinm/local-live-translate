"""Where models run. Both engines ask here so they never disagree."""
import os
from importlib.metadata import PackageNotFoundError, distribution

# Keep the handle alive: closing it removes the DLL search path.
_cublas_dll_directory = None
if os.name == "nt":
    try:
        _cublas_bin = distribution("nvidia-cublas-cu12").locate_file("nvidia/cublas/bin")
    except PackageNotFoundError:
        pass  # CPU-only setups or a system CUDA installation remain supported.
    else:
        if _cublas_bin.is_dir():
            _cublas_dll_directory = os.add_dll_directory(str(_cublas_bin))
            # CTranslate2 also loads libraries with the native Windows loader.
            os.environ["PATH"] = str(_cublas_bin) + os.pathsep + os.environ.get("PATH", "")


def cuda_available() -> bool:
    import ctranslate2
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve(device: str) -> str:
    """'auto' -> 'cuda' when a usable GPU exists, else 'cpu'."""
    if device == "auto":
        return "cuda" if cuda_available() else "cpu"
    if device not in ("cuda", "cpu"):
        raise ValueError(f"Unknown device {device!r}; use auto, cuda or cpu")
    if device == "cuda" and not cuda_available():
        raise ValueError("CUDA was requested but no CUDA device is available")
    return device


def resolve_compute_type(device: str, compute_type: str) -> str:
    import ctranslate2
    if compute_type == "auto":
        return "float16" if device == "cuda" else "int8"
    supported = ctranslate2.get_supported_compute_types(device)
    if compute_type not in supported:
        raise ValueError(f"Compute type {compute_type!r} is not supported on {device}. "
                         f"Supported: {', '.join(sorted(supported))}")
    return compute_type
