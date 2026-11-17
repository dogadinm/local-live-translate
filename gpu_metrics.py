"""Optional device-wide NVIDIA memory sampling, without importing CUDA models."""
import csv
import io
import math
import os
import shutil
import subprocess


def parse_gpu_memory(output):
    samples = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        if len(row) != 3:
            continue
        uuid, name, memory = (field.strip() for field in row)
        try:
            memory = float(memory)
        except ValueError:
            memory = None
        if memory is not None and (not math.isfinite(memory) or memory < 0):
            memory = None
        if uuid:
            samples.append({"uuid": uuid, "name": name, "memory_used_mib": memory})
    return samples


class NvidiaMemorySampler:
    def __init__(self):
        self.executable = shutil.which("nvidia-smi")

    def sample(self):
        if not self.executable:
            raise RuntimeError("nvidia-smi is not available")
        result = subprocess.run(
            [self.executable, "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        samples = parse_gpu_memory(result.stdout)
        if not samples:
            raise RuntimeError("nvidia-smi returned no GPU samples")
        return samples
