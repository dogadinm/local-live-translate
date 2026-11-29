"""Device-wide NVIDIA memory and utilisation via nvidia-smi (no CUDA import)."""
import csv
import io
import math
import os
import shutil
import subprocess


def _number(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def parse(output: str) -> list[dict]:
    samples = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        if len(row) != 4:
            continue
        uuid, name, memory, utilization = (field.strip() for field in row)
        if uuid:
            samples.append({"uuid": uuid, "name": name, "memory_used_mib": _number(memory),
                            "utilization_percent": _number(utilization)})
    return samples


class NvidiaSampler:
    def __init__(self):
        self.executable = shutil.which("nvidia-smi")

    def sample(self) -> list[dict]:
        if not self.executable:
            raise RuntimeError("nvidia-smi is not available")
        result = subprocess.run(
            [self.executable, "--query-gpu=uuid,name,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        samples = parse(result.stdout)
        if not samples:
            raise RuntimeError("nvidia-smi returned no GPU samples")
        return samples
