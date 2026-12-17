"""Current allocation constraints and numerical pool budgeting."""
import os
import sys
from pathlib import Path
from unittest.mock import Mock
import pytest
from neutron_imaging_tools import resources


def test_detect_combines_affinity_slurm_cgroup_and_available_memory(monkeypatch):
    files = {'/proc/meminfo': 'MemAvailable: 16777216 kB',
             '/sys/fs/cgroup/cpu.max': '250000 100000',
             '/sys/fs/cgroup/memory.max': str(8 * 1024 ** 3),
             '/sys/fs/cgroup/memory.current': str(2 * 1024 ** 3)}
    monkeypatch.setattr(resources, '_read', lambda path: files.get(str(path), ''))
    monkeypatch.setattr(resources, '_cgroup_paths', lambda: [Path('/sys/fs/cgroup')])
    monkeypatch.setattr(os, 'cpu_count', lambda: 32)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '4')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '4096')
    result = resources.detect_local_limits()
    assert result == {'cpus': 2, 'physical_cpus': 2, 'memory_gb': 4, 'memory_bytes': 4 * 1024 ** 3,
                      'allocation_bytes': 4 * 1024 ** 3, 'allocation_constrained': True,
                      'reclaimable_file_bytes': 0}


def test_resource_resolution_caps_without_mutating_request(monkeypatch):
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 3, 'memory_gb': 5})
    request = {'cpus': 12, 'memory_gb': 20, 'gpus': 0}
    assert resources.resolve_local_resources(request) == {'cpus': 3, 'memory_gb': 5, 'gpus': 0}
    assert request['cpus'] == 12
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 1, 'memory_gb': 0})
    with pytest.raises(MemoryError, match='1 GiB'):
        resources.resolve_local_resources(request)


def test_context_restores_initialized_numba_environment_and_affinity(monkeypatch):
    fake = Mock()
    fake.config.NUMBA_NUM_THREADS = 8
    fake.get_num_threads.return_value = 8
    monkeypatch.setitem(sys.modules, 'numba', fake)
    monkeypatch.setenv('NUMBA_NUM_THREADS', '8')
    monkeypatch.setenv('OMP_NUM_THREADS', '7')
    affinity_calls = []
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(os, 'sched_setaffinity', lambda pid, mask: affinity_calls.append(set(mask)))
    with resources.resource_context({'cpus': 2}):
        assert os.environ['NUMBA_NUM_THREADS'] == '8'
        assert os.environ['OMP_NUM_THREADS'] == '2'
        assert {0, 1} in affinity_calls
    assert os.environ['OMP_NUM_THREADS'] == '7'
    assert affinity_calls[-1] == {0, 1, 2, 3}
    assert fake.set_num_threads.call_args_list[0].args == (2,)
    assert fake.set_num_threads.call_args_list[-1].args == (8,)


def test_cgroup_available_includes_reclaimable_inactive_cache(monkeypatch):
    gib = 1024 ** 3
    files = {'/proc/meminfo': 'MemAvailable: 16777216 kB',
             '/sys/fs/cgroup/memory.max': str(8 * gib),
             '/sys/fs/cgroup/memory.current': str(8 * gib),
             '/sys/fs/cgroup/memory.stat': f'inactive_file {3 * gib}'}
    monkeypatch.setattr(resources, '_read', lambda path: files.get(str(path), ''))
    monkeypatch.setattr(resources, '_cgroup_paths', lambda: [Path('/sys/fs/cgroup')])
    monkeypatch.delenv('SLURM_MEM_PER_NODE', raising=False)
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    assert resources.detect_local_limits()['memory_gb'] == 3


@pytest.mark.parametrize("v1", [True, False])
def test_dirty_and_shared_pages_excluded_from_reclaimable_file_cache(monkeypatch, v1):
    gib = 1024 ** 3
    root = Path("/test-cgroup")
    prefix = "total_" if v1 else ""
    fields = {"active_file": 11, "inactive_file": 2, "shmem": 1,
              ("cache" if v1 else "file"): 13,
              ("dirty" if v1 else "file_dirty"): 1,
              ("writeback" if v1 else "file_writeback"): 1}
    files = {root / ("memory.limit_in_bytes" if v1 else "memory.max"): str(20 * gib),
             root / ("memory.usage_in_bytes" if v1 else "memory.current"): str(19 * gib),
             root / "memory.stat": "\n".join(f"{prefix}{k} {v * gib}" for k,v in fields.items())}
    for key in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(resources, "_read", lambda p: files.get(p, ""))
    monkeypatch.setattr(resources, "_cgroup_paths", lambda: [root])
    limits = resources.detect_local_limits()
    assert limits["memory_bytes"] == 11 * gib
    assert limits["allocation_bytes"] == 20 * gib
    assert limits["reclaimable_file_bytes"] == 10 * gib
    assert resources.resolve_local_resources({"cpus": 1, "memory_gb": 32}, process_cap=True)["memory_gb"] == 20


def test_physical_cores_count_hyperthread_siblings_once(monkeypatch):
    """A Slurm 40-core job on a 2-way SMT node exposes 80 logical CPUs."""
    files = {'/proc/meminfo': f'MemTotal: {256 * 1024 ** 2} kB\nMemAvailable: {200 * 1024 ** 2} kB'}
    for cpu in range(8):
        files[f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list'] = f'{cpu % 4},{cpu % 4 + 4}'
    monkeypatch.setattr(resources, '_read', lambda path: files.get(str(path), ''))
    monkeypatch.setattr(resources, '_cgroup_paths', lambda: [])
    monkeypatch.setattr(os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    monkeypatch.delenv('SLURM_MEM_PER_NODE', raising=False)
    limits = resources.detect_local_limits()
    assert (limits['cpus'], limits['physical_cpus']) == (8, 4)
    recommended = resources.recommended_resources(limits)
    assert recommended['cpus'] == 4 and recommended['logical_cpus'] == 8
    assert recommended['memory_gb'] == int(256 * 0.85)


def test_desktop_without_proc_uses_system_memory(monkeypatch):
    import psutil

    gib = 1024 ** 3
    monkeypatch.setattr(resources, "_read", lambda path: "")
    monkeypatch.setattr(resources, "_cgroup_paths", lambda: [])
    monkeypatch.setattr(psutil, "virtual_memory", lambda: Mock(total=16*gib, available=5*gib))
    for key in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(key, raising=False)
    limits = resources.detect_local_limits()
    assert limits["memory_bytes"] == 5*gib
    assert limits["allocation_bytes"] == 16*gib
    assert not limits["allocation_constrained"]


def test_slurm_ssh_session_caps_saved_cpu_budget(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setattr(resources, "detect_local_limits",
                        lambda: {"cpus": 40, "physical_cpus": 20, "memory_gb": 128})
    assert resources.resolve_local_resources({"cpus": 40, "memory_gb": 10})["cpus"] == 20
