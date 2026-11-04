"""Discovery of GPUs that are actually free to use.

The machine is shared, so we never assume GPU 0 is available: we ask nvidia-smi
how much memory is already committed and only hand back the idle devices.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

# A GPU with less than this much memory in use is considered idle. Driver/ECC
# overhead alone accounts for a few dozen MiB on an otherwise empty A100.
FREE_MEMORY_THRESHOLD_MIB = 2048


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_pct: int

    @property
    def is_free(self) -> bool:
        return self.memory_used_mib < FREE_MEMORY_THRESHOLD_MIB

    def __str__(self) -> str:
        return (
            f"GPU {self.index} ({self.name}): "
            f"{self.memory_used_mib}/{self.memory_total_mib} MiB used, "
            f"{self.utilization_pct}% util"
        )


def query_gpus() -> list[GpuInfo]:
    """Return every visible GPU with its current memory/utilisation."""
    fields = "index,name,memory.used,memory.total,utilization.gpu"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    gpus = []
    for line in out.strip().splitlines():
        index, name, used, total, util = (part.strip() for part in line.split(","))
        gpus.append(
            GpuInfo(
                index=int(index),
                name=name,
                memory_used_mib=int(used),
                memory_total_mib=int(total),
                utilization_pct=int(util),
            )
        )
    return gpus


def pick_free_gpus(count: int, requested: list[int] | None = None) -> list[int]:
    """Pick `count` idle GPU indices, or validate the ones the user asked for.

    Raises RuntimeError if the request cannot be satisfied, so a run never
    silently lands on a device someone else is using.
    """
    gpus = {gpu.index: gpu for gpu in query_gpus()}

    if requested:
        missing = [i for i in requested if i not in gpus]
        if missing:
            raise RuntimeError(f"Requested GPUs do not exist: {missing}")
        busy = [str(gpus[i]) for i in requested if not gpus[i].is_free]
        if busy:
            print("[gpus] WARNING: using GPUs that are not idle:")
            for line in busy:
                print(f"[gpus]   {line}")
        return list(requested)

    free = [gpu for gpu in gpus.values() if gpu.is_free]
    if len(free) < count:
        detail = "\n".join(f"  {gpu}" for gpu in gpus.values())
        raise RuntimeError(
            f"Need {count} free GPUs but only found {len(free)}.\n"
            f"Current state:\n{detail}\n"
            f"Override with --gpus if you know better."
        )

    chosen = [gpu.index for gpu in free[:count]]
    print(f"[gpus] Selected free GPUs {chosen} out of {sorted(gpus)}")
    for gpu in free[:count]:
        print(f"[gpus]   {gpu}")
    return chosen
