# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NUMA startup report: probes on real memory and the alignment verdict."""

import ctypes
import logging
import mmap
import os
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kvcr.runtime import numa
from kvcr.types import RegionDescriptor

linux_numa = pytest.mark.skipif(
    not numa._NODES.is_dir() or os.uname().machine not in numa._MOVE_PAGES,
    reason="needs Linux NUMA sysfs and a known move_pages syscall",
)


def test_cpulist_parses_ranges_and_single_cpus():
    assert numa._cpulist("0-2,8,10-11\n") == {0, 1, 2, 8, 10, 11}
    assert numa._cpulist("\n") == set()


@linux_numa
def test_real_probes_report_online_nodes(caplog):
    caplog.set_level(logging.DEBUG, logger=numa.__name__)
    online = numa._cpulist((numa._NODES / "online").read_text())
    assert numa.cpu_nodes() and numa.cpu_nodes() <= online
    with mmap.mmap(-1, 8 * mmap.PAGESIZE) as buffer:
        view = ctypes.c_char.from_buffer(buffer)
        addr = ctypes.addressof(view)
        del view
        untouched = numa.dram_nodes(addr, len(buffer))
        buffer[: 4 * mmap.PAGESIZE] = b"x" * (4 * mmap.PAGESIZE)
        touched = numa.dram_nodes(addr, len(buffer))
    if "move_pages failed" in caplog.text:
        pytest.skip("move_pages is denied here")
    assert untouched == Counter()
    assert sum(touched.values()) == 4 and set(touched) <= online


def _report(monkeypatch, tmp_path, regions, gpu=0, dram=(), cpus=frozenset({0})):
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    monkeypatch.setattr(numa, "gpu_node", Mock(return_value=gpu))
    monkeypatch.setattr(numa, "dram_nodes", Mock(return_value=Counter(dict(dram))))
    monkeypatch.setattr(numa, "cpu_nodes", Mock(return_value=set(cpus)))
    numa.log_numa_alignment(regions)


_REGIONS = [
    RegionDescriptor(mem_type="VRAM", device_Id=0, addr=0, size=4096),
    RegionDescriptor(addr=4096, size=4096),
]


@pytest.mark.parametrize(
    ("gpu", "dram", "cpus", "aligned"),
    [
        (0, {0: 64}, {0, 1}, True),  # pool on the GPU's node, CPUs unpinned
        (0, {1: 64}, {0, 1}, False),  # pool on the far node
        (0, {0: 32, 1: 32}, {0, 1}, False),  # pool split across nodes
        (0, {0: 64}, {1}, False),  # CPUs pinned away from the GPU
        (None, {1: 64}, {1}, True),  # GPU node unknown: compare with the CPUs
        (None, {1: 64}, {0}, False),
        (0, {}, {0}, True),  # DRAM placement unknown is not a mismatch
    ],
)
def test_verdict(monkeypatch, tmp_path, caplog, gpu, dram, cpus, aligned):
    caplog.set_level(logging.INFO, logger=numa.__name__)
    _report(monkeypatch, tmp_path, _REGIONS, gpu, dram.items(), cpus)
    (record,) = caplog.records
    assert record.levelno == (logging.INFO if aligned else logging.WARNING)
    verdict = "aligned" if aligned else "misaligned"
    assert record.getMessage().startswith(f"KVCR NUMA {verdict}:")


def test_only_dram_is_sampled_over_its_strided_extent(monkeypatch, tmp_path):
    regions = [
        RegionDescriptor(addr=4096, size=100, stride=1000, count=3),
        RegionDescriptor(mem_type="VRAM", device_Id=2, addr=0, size=4096, count=2),
        RegionDescriptor(mem_type="VRAM", device_Id=2, addr=8192, size=4096),
        RegionDescriptor(mem_type="FILE", addr=0, size=4096),
    ]
    _report(monkeypatch, tmp_path, regions)
    numa.dram_nodes.assert_called_once_with(4096, 2100)
    numa.gpu_node.assert_called_once_with(2)


def test_probe_failure_never_raises(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=numa.__name__)
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    monkeypatch.setattr(numa, "dram_nodes", Mock(return_value=Counter()))
    monkeypatch.setattr(numa, "cpu_nodes", Mock(side_effect=PermissionError))
    numa.log_numa_alignment(_REGIONS[1:])
    assert [r.getMessage() for r in caplog.records] == ["KVCR NUMA report failed"]


def test_no_report_without_numa_sysfs(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=numa.__name__)
    monkeypatch.setattr(numa, "_NODES", tmp_path / "missing")
    numa.log_numa_alignment(_REGIONS)
    assert not caplog.records


@pytest.mark.parametrize(
    ("result", "value", "node"), [(0, 3, 3), (0, -1, None), (100, 3, None)]
)
def test_gpu_node_reads_the_host_numa_attribute(monkeypatch, result, value, node):
    def get_attribute(pointer, attribute, device):
        assert attribute == numa._CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
        pointer._obj.value = value
        return result

    driver = SimpleNamespace(
        cuInit=lambda flags: 0,
        cuDeviceGet=lambda pointer, ordinal: 0,
        cuDeviceGetAttribute=get_attribute,
    )
    monkeypatch.setattr(numa.ctypes, "CDLL", lambda name: driver)
    assert numa.gpu_node(0) == node


def test_gpu_node_is_unknown_without_the_cuda_driver(monkeypatch):
    monkeypatch.setattr(numa.ctypes, "CDLL", Mock(side_effect=OSError))
    assert numa.gpu_node(0) is None
