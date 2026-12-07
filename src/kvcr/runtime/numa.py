# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Best-effort startup report of where registered memory sits on NUMA nodes."""

import contextlib
import ctypes
import logging
import mmap
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from ..types import RegionDescriptor

logger = logging.getLogger(__name__)
_NODES = Path("/sys/devices/system/node")
_MOVE_PAGES = {"x86_64": 279, "aarch64": 239}
_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134
_SAMPLES = 64  # pages probed per DRAM region


def log_numa_alignment(regions: Iterable[RegionDescriptor]) -> None:
    """Log GPU, DRAM and CPU-affinity nodes; warn when they differ. Never raises."""
    try:
        if not _NODES.is_dir():
            return
        regions = list(regions)
        devices = sorted({r.device_Id for r in regions if r.mem_type == "VRAM"})
        gpus = {device: gpu_node(device) for device in devices}
        dram: Counter[int] = Counter()
        for region in regions:
            if region.mem_type == "DRAM":
                extent = region.size + (region.count - 1) * (
                    region.stride or region.size
                )
                dram.update(dram_nodes(region.addr, extent))
        cpus = cpu_nodes()
    except Exception:
        logger.debug("KVCR NUMA report failed", exc_info=True)
        return
    # DRAM belongs on the GPUs' nodes, or on the CPUs' nodes without a GPU.
    target = {node for node in gpus.values() if node is not None} or cpus
    aligned = set(dram) <= target <= cpus
    (logger.info if aligned else logger.warning)(
        "KVCR NUMA %s: GPU host node by device %s, DRAM sampled pages by node %s, "
        "CPU affinity nodes %s",
        "aligned" if aligned else "misaligned",
        gpus or "none",
        dict(sorted(dram.items())) or "unknown",
        sorted(cpus),
    )


def gpu_node(device: int) -> int | None:
    """The host node closest to CUDA ``device``, or None when unknown."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    handle, node = ctypes.c_int(), ctypes.c_int()
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGet(ctypes.byref(handle), device)
        or cuda.cuDeviceGetAttribute(
            ctypes.byref(node), _CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, handle
        )
    ):
        return None
    return node.value if node.value >= 0 else None


def dram_nodes(addr: int, size: int) -> Counter[int]:
    """Nodes of up to ``_SAMPLES`` evenly spaced pages, skipping non-resident ones."""
    number = _MOVE_PAGES.get(os.uname().machine)
    if number is None or size <= 0:
        return Counter()
    first, last = addr // mmap.PAGESIZE, (addr + size - 1) // mmap.PAGESIZE
    count = min(_SAMPLES, last - first + 1)
    pages = (ctypes.c_void_p * count)(
        *(
            (first + (last - first) * i // max(count - 1, 1)) * mmap.PAGESIZE
            for i in range(count)
        )
    )
    status = (ctypes.c_int * count)()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    # Without target nodes move_pages only reports each page's node, or -errno.
    if (
        libc.syscall(
            ctypes.c_long(number),
            ctypes.c_long(0),
            ctypes.c_long(count),
            pages,
            None,
            status,
            ctypes.c_long(0),
        )
        < 0
    ):
        # Container seccomp profiles commonly deny move_pages without CAP_SYS_NICE.
        logger.debug("KVCR NUMA move_pages failed: %s", os.strerror(ctypes.get_errno()))
        return Counter()
    return Counter(node for node in status if node >= 0)


def cpu_nodes() -> set[int]:
    """Nodes holding at least one CPU this thread may run on."""
    allowed = os.sched_getaffinity(0)
    nodes = set()
    for path in _NODES.glob("node[0-9]*"):
        with contextlib.suppress(OSError):
            if allowed & _cpulist((path / "cpulist").read_text()):
                nodes.add(int(path.name.removeprefix("node")))
    return nodes


def _cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in filter(None, text.strip().split(",")):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus
