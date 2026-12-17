"""Resource budgets for the current process and its numerical libraries.

Memory is an allocation planning budget; operating-system cgroups, when present,
provide enforcement. No virtual address-space limit is installed.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import math
import os
import sys
import threading
from pathlib import Path

_RESOURCE_LOCK = threading.RLock()
_GIB = 1024 ** 3
_THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'NUMBA_NUM_THREADS')


def _read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return ''


def _positive_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def _cgroup_paths():
    """Include the current group and ancestors, whose limits also apply."""
    paths = []
    for line in _read('/proc/self/cgroup').splitlines():
        try:
            _, controllers, relative = line.split(':', 2)
        except ValueError:
            continue
        roots = ['/sys/fs/cgroup'] if not controllers else [
            '/sys/fs/cgroup/' + controller for controller in controllers.split(',')]
        for root in roots:
            base = Path(root)
            current = base / relative.lstrip('/')
            if '..' in current.parts:
                continue
            while current == base or base in current.parents:
                paths.append(current)
                if current == base:
                    break
                current = current.parent
    return list(dict.fromkeys(paths + [Path('/sys/fs/cgroup')] ))


def _physical_cores(cpus):
    """Count distinct physical cores (hyperthread sibling groups) among ``cpus``."""
    groups = set()
    for cpu in cpus:
        siblings = _read(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        if not siblings:
            return None
        groups.add(siblings)
    return len(groups) or None


def detect_local_limits():
    """Return conservative CPU and available-memory limits in this context.

    ``cpus`` is the logical-CPU cap. ``physical_cpus`` counts cores rather than
    hyperthreads; Slurm on hyperthreaded nodes grants both siblings of each
    requested core, so a ``--cpus-per-task=40`` job can see 80 logical CPUs.
    """
    cpu_limits = [os.cpu_count() or 1]
    try:
        cpu_limits.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    slurm_cpus = _positive_number(os.environ.get('SLURM_CPUS_PER_TASK'))
    if slurm_cpus:
        cpu_limits.append(max(1, int(slurm_cpus)))
    memory_limits = []
    allocation_limits = []
    cgroup_memory = []
    meminfo = {}
    for line in _read('/proc/meminfo').splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1].isdigit():
            meminfo[fields[0].rstrip(':')] = int(fields[1]) * 1024
    if meminfo.get('MemAvailable'):
        memory_limits.append(meminfo['MemAvailable'])
    elif meminfo.get('MemTotal'):
        memory_limits.append(meminfo['MemTotal'])
    for group in _cgroup_paths():
        quota = _read(group / 'cpu.max').split()
        if len(quota) == 2 and _positive_number(quota[0]) and _positive_number(quota[1]):
            cpu_limits.append(max(1, int(float(quota[0]) / float(quota[1]))))
        else:
            quota_value = _positive_number(_read(group / 'cpu.cfs_quota_us'))
            period = _positive_number(_read(group / 'cpu.cfs_period_us'))
            if quota_value and period:
                cpu_limits.append(max(1, int(quota_value / period)))
        for limit_file, used_file in [('memory.max', 'memory.current'),
                                      ('memory.limit_in_bytes', 'memory.usage_in_bytes')]:
            limit = _positive_number(_read(group / limit_file))
            if limit and limit < 2 ** 60:
                used = _positive_number(_read(group / used_file)) or 0
                # Both file LRUs contain evictable pages. Only credit the
                # clean file-backed part, excluding shmem and pending I/O.
                stats = {}
                for line in _read(group / 'memory.stat').splitlines():
                    fields = line.split()
                    if len(fields) == 2:
                        stats[fields[0]] = int(_positive_number(fields[1]) or 0)
                def stat(name, default=0):
                    return stats.get('total_' + name, stats.get(name, default))
                file_lru = stat('inactive_file') + stat('active_file')
                file_backed = stat('cache', stat('file', file_lru))
                dirty = stat('dirty', stat('file_dirty')) + stat('writeback', stat('file_writeback'))
                clean = max(0, min(file_lru, file_backed - stat('shmem')) - dirty)
                reclaimable = min(int(used), clean)
                headroom = max(0, int(limit - used) + reclaimable)
                allocation_limits.append(int(limit))
                memory_limits.append(headroom)
                cgroup_memory.append((headroom, int(limit), reclaimable))
    per_node = _positive_number(os.environ.get('SLURM_MEM_PER_NODE'))
    per_cpu = _positive_number(os.environ.get('SLURM_MEM_PER_CPU'))
    slurm_mb = per_node or ((per_cpu or 0) * (slurm_cpus or min(cpu_limits)))
    if slurm_mb:
        allocation_limits.append(int(slurm_mb * 1024 ** 2))
        memory_limits.append(allocation_limits[-1])
    if not meminfo and not cgroup_memory:
        # Windows and macOS have no /proc/meminfo. Still respect scheduler limits.
        import psutil

        memory = psutil.virtual_memory()
        memory_limits.append(memory.available)
        meminfo["MemTotal"] = memory.total
    memory_bytes = min(memory_limits)
    allocation_constrained = bool(allocation_limits)
    if meminfo.get('MemTotal'):
        allocation_limits.append(meminfo['MemTotal'])
    cpus = max(1, min(cpu_limits))
    try:
        physical = _physical_cores(sorted(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        physical = None
    if physical is None and not sys.platform.startswith("linux"):
        import psutil

        physical = psutil.cpu_count(logical=False)
    physical = max(1, min(cpus, physical or cpus))
    return {'cpus': cpus, 'physical_cpus': physical, 'memory_bytes': memory_bytes,
            'memory_gb': memory_bytes // _GIB,
            'allocation_bytes': min(allocation_limits, default=memory_bytes),
            'allocation_constrained': allocation_constrained,
            'reclaimable_file_bytes': min(cgroup_memory)[2] if cgroup_memory else 0}


def recommended_resources(limits=None, *, memory_fraction=0.85):
    """Suggested local budgets: physical cores and most of the allocation.

    Numerical kernels gain little from hyperthread siblings, so the CPU budget
    defaults to physical cores. Memory defaults to ``memory_fraction`` of the
    allocation (cgroup/Slurm limit, else total RAM), leaving room for the GUI.
    """
    limits = detect_local_limits() if limits is None else limits
    allocation = limits.get('allocation_bytes', limits['memory_bytes'])
    return {
        'cpus': int(limits.get('physical_cpus', limits['cpus'])),
        'logical_cpus': int(limits['cpus']),
        'memory_gb': max(1, int(allocation * memory_fraction // _GIB)),
        'allocation_gb': allocation / _GIB,
        'available_gb': limits['memory_bytes'] / _GIB,
        'slurm_job': os.environ.get('SLURM_JOB_ID'),
    }


def resolve_local_resources(resources, *, process_cap=False):
    """Cap requested CPUs and integer GiB against current runtime availability."""
    result = dict(resources)
    for name in ('cpus', 'memory_gb'):
        value = result.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    limits = detect_local_limits()
    # The staged workflow checks its allocations against byte-level headroom
    # and RSS. Keep its total process cap separate from those incremental limits.
    if process_cap:
        allocation = limits.get('allocation_bytes', limits['memory_gb'] * _GIB)
        cap = max(1, math.ceil(allocation / _GIB))
    else:
        cap = limits['memory_gb']
    if cap < 1:
        raise MemoryError('Local execution requires at least 1 GiB of available memory')
    cpu_cap = limits['cpus']
    # SSH into a Slurm allocation can expose both SMT siblings but omit
    # SLURM_CPUS_PER_TASK. Do not let a saved workstation budget double the grant.
    if os.environ.get("SLURM_JOB_ID") and not os.environ.get("SLURM_CPUS_PER_TASK"):
        cpu_cap = limits.get("physical_cpus", cpu_cap)
    result['cpus'] = min(result['cpus'], cpu_cap)
    result['memory_gb'] = min(result['memory_gb'], cap)
    return result


def resource_environment(resources):
    """Return child environment settings for all supported numerical pools."""
    cpus = resources['cpus']
    if not isinstance(cpus, int) or isinstance(cpus, bool) or cpus < 1:
        raise ValueError('cpus must be a positive integer')
    return {name: str(cpus) for name in _THREAD_VARIABLES}


@contextmanager
def resource_context(resources):
    """Apply numerical thread budgets, restoring settings on exit.

    Environment, native pools and affinity are process-wide. Serialize jobs
    across GUI windows while allowing nested scopes in the same worker.
    """
    with _RESOURCE_LOCK, _resource_scope(resources):
        yield resources


@contextmanager
def _resource_scope(resources):
    from ._bm3d_worker import worker_scope

    environment = resource_environment(resources)
    # An initialized Numba pool cannot be resized through its environment.
    if 'numba' in sys.modules:
        environment.pop('NUMBA_NUM_THREADS', None)
    previous = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    numba = None
    previous_numba = None
    affinities = {}
    default_affinity = None
    if hasattr(os, 'sched_getaffinity'):
        try:
            default_affinity = os.sched_getaffinity(0)
            allowed = set(sorted(default_affinity)[:resources['cpus']])
            for task in Path('/proc/self/task').iterdir():
                try:
                    tid = int(task.name)
                    affinities[tid] = os.sched_getaffinity(tid)
                    os.sched_setaffinity(tid, affinities[tid] & allowed or allowed)
                except (OSError, ValueError):
                    pass
        except OSError:
            pass
    try:
        with ExitStack() as stack:
            stack.enter_context(worker_scope(resources['cpus']))
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:
                pass
            else:
                stack.enter_context(threadpool_limits(limits=resources['cpus']))
            try:
                import numba
            except ImportError:
                pass
            else:
                previous_numba = numba.get_num_threads()
                numba.set_num_threads(min(resources['cpus'], numba.config.NUMBA_NUM_THREADS))
            yield resources
    finally:
        if numba is not None and previous_numba is not None:
            numba.set_num_threads(previous_numba)
        if default_affinity is not None:
            for task in Path('/proc/self/task').iterdir():
                try:
                    tid = int(task.name)
                    os.sched_setaffinity(tid, affinities.get(tid, default_affinity))
                except (OSError, ValueError):
                    pass
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
