"""Explicit local and Slurm workflow execution (no submission during imports)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import uuid

from neutron_imaging_tools.resources import resolve_local_resources, resource_environment


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _path(value):
    result = str(Path(value).expanduser().resolve())
    if "\n" in result or "\r" in result or "\x00" in result:
        raise ValueError("Execution paths cannot contain newlines or NUL")
    return result


def _positive(value, name, allow_zero=False):
    if not isinstance(value, int) or isinstance(value, bool) or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer")
    return value


def _resources(resources):
    result = {"cpus": 10, "gpus": 1, "memory_gb": 20, "walltime": "05:00:00",
              "partition": "mit_normal_gpu", "account": None, "python": sys.executable,
              "gpu_type": None}
    if resources is not None and (not isinstance(resources, dict) or set(resources) - set(result)):
        raise ValueError("Unsupported execution resources")
    result.update(resources or {})
    for key in ("cpus", "memory_gb"):
        _positive(result[key], key)
    _positive(result["gpus"], "gpus", allow_zero=True)
    if not re.fullmatch(r"(?:\d+-)?\d{1,3}:[0-5]\d:[0-5]\d", str(result["walltime"])):
        raise ValueError("walltime must be HH:MM:SS or D-HH:MM:SS")
    for key in ("partition", "account", "gpu_type"):
        if result[key] is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", str(result[key])):
            raise ValueError(f"Invalid Slurm {key}")
    if not isinstance(result["python"], str) or not result["python"] or any(c in result["python"] for c in "\n\r\x00"):
        raise ValueError("python must be a single executable path")
    return result


def _command(recipe_path, run_dir, resources, until="reconstruct", resume=True, progress_path=None):
    if until not in ("prepare", "reconstruct"):
        raise ValueError("until must be prepare or reconstruct")
    command = [resources["python"], "-m", "neutron_imaging_tools.cli", "run", _path(recipe_path),
               "--run-dir", _path(run_dir), "--until", until]
    if not resume:
        command.append("--no-resume")
    if progress_path is not None:
        command.extend(("--progress-file", _path(progress_path)))
    return command


def render_slurm_script(recipe_path, run_dir, resources=None, *, until="reconstruct", resume=True,
                        progress_path=None):
    """Render a shell-quoted job script; rendering never submits a job."""
    resources = _resources(resources)
    run_dir = _path(run_dir)
    lines = ["#!/bin/bash", "#SBATCH --job-name=nit-workflow", "#SBATCH --ntasks=1",
             f"#SBATCH --cpus-per-task={resources['cpus']}", f"#SBATCH --mem={resources['memory_gb']}G",
             f"#SBATCH --time={resources['walltime']}",
             f"#SBATCH --output={shlex.quote(str(Path(run_dir) / 'slurm-%j.out'))}",
             f"#SBATCH --error={shlex.quote(str(Path(run_dir) / 'slurm-%j.err'))}"]
    if resources["gpus"]:
        model = f":{resources['gpu_type']}" if resources["gpu_type"] else ""
        lines.append(f"#SBATCH --gres=gpu{model}:{resources['gpus']}")
    for key in ("partition", "account"):
        if resources[key]:
            lines.append(f"#SBATCH --{key}={resources[key]}")
    lines.extend(["", "set -euo pipefail"])
    lines.extend(f"export {name}={value}" for name, value in resource_environment(resources).items())
    lines.extend([shlex.join(_command(recipe_path, run_dir, resources, until, resume, progress_path)), ""])
    return "\n".join(lines)


def choose_slurm_gpu_type(recipe_path, run_dir, resources, gpu_types):
    """Compare test-only estimates and return one allowed type to submit."""
    if len(gpu_types) <= 1:
        return next(iter(gpu_types), None)

    def estimate(model):
        script = render_slurm_script(recipe_path, run_dir, {**resources, "gpu_type": model})
        try:
            response = subprocess.run(
                ["sbatch", "--test-only"], input=script, capture_output=True, text=True, timeout=8,
                env={**os.environ, "SLURM_TIME_FORMAT": "standard"},
            )
        except subprocess.TimeoutExpired:
            return model, None, "scheduler query timed out"
        message = (response.stderr or response.stdout).strip()
        if response.returncode:
            return model, None, message.splitlines()[-1] if message else "request rejected"
        match = re.search(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", response.stdout + response.stderr)
        return model, match[0] if match else "", None

    with ThreadPoolExecutor(max_workers=min(4, len(gpu_types))) as pool:
        estimates = list(pool.map(estimate, gpu_types))
    accepted = [(not start, start, model) for model, start, error in estimates if error is None]
    if not accepted:
        details = "\n".join(f"{model} {error}" for model, _, error in estimates)
        raise RuntimeError(f"Slurm could not estimate a start for the allowed GPU types.\n{details}")
    return min(accepted)[2]


def _attempt(run_dir, kind):
    directory = Path(run_dir).expanduser().resolve() / "attempts" / f"{kind}-{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _snapshot_recipe(recipe_path, attempt, resources, *, local=False):
    from .workflow import load_recipe, save_recipe
    request = load_recipe(recipe_path)
    effective = _resources({**request["execution"], **(resources or {})})
    if local:
        effective = resolve_local_resources(effective, process_cap=True)
    request["execution"].update(effective)
    destination = save_recipe(request, attempt / "recipe.json")
    if os.name != "nt":  # Windows read-only files prevent cleanup of completed attempts.
        destination.chmod(0o444)
    return destination, effective


def submit_slurm(recipe_path, run_dir, resources=None, *, dry_run=False, until="reconstruct", resume=True):
    """Save a reviewable script and submit it only when ``dry_run=False``."""
    overrides = resources
    resources = _resources(resources)
    # Validate paths/resources before creating the attempt. The executed request
    # is then frozen now, including while a submitted job waits in the queue.
    render_slurm_script(recipe_path, run_dir, resources, until=until, resume=resume)
    attempt = _attempt(run_dir, "slurm")
    snapshot, resources = _snapshot_recipe(recipe_path, attempt, overrides)
    progress_path = attempt / "progress.json"
    script = render_slurm_script(snapshot, run_dir, resources, until=until, resume=resume,
                                 progress_path=progress_path)
    script_path = attempt / "job.sbatch"
    script_path.write_text(script, encoding="utf-8")
    command = ["sbatch", "--parsable", str(script_path)]
    record = {"kind": "slurm", "status": "dry_run" if dry_run else "submitting", "created": _now(),
              "job_id": None, "command": command, "script_path": str(script_path),
              "attempt_dir": str(attempt), "status_path": str(attempt / "status.json"),
              "progress_path": str(progress_path),
              "recipe_path": str(snapshot), "source_recipe_path": _path(recipe_path),
              "run_dir": _path(run_dir), "resources": resources, "until": until, "resume": resume}
    _write_json(record["status_path"], record)
    if dry_run:
        return record
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not re.fullmatch(r"\d+(?:_[\d\[\],%-]+)?", job_id):
            raise RuntimeError(f"Unexpected sbatch --parsable response: {result.stdout!r}")
        record.update(job_id=job_id, status="submitted", submitted=_now(), stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        record.update(status="submission_failed", error=str(exc))
        _write_json(record["status_path"], record)
        raise
    _write_json(record["status_path"], record)
    return record


def _job_id(value):
    value = str(value)
    if not re.fullmatch(r"\d+(?:_[\d\[\],%-]+)?", value):
        raise ValueError("Invalid Slurm job ID")
    return value


def poll_slurm(job_id):
    """Read queue state, falling back to accounting for completed jobs."""
    job_id = _job_id(job_id)
    queue = subprocess.run(["squeue", "--noheader", "--jobs", job_id, "--format=%i|%T|%R"],
                           capture_output=True, text=True)
    # Slurm can return an error instead of an empty queue once the controller
    # drops a finished job. Accounting retains its final state and exit code.
    if queue.returncode and "invalid job id" not in queue.stderr.lower():
        queue.check_returncode()
    rows = [line.split("|", 2) for line in queue.stdout.splitlines() if line.strip()]
    if rows:
        return {"job_id": job_id, "source": "squeue", "jobs": [
            {"job_id": row[0].strip(), "state": row[1].strip(), "reason": row[2].strip()} for row in rows],
            "state": rows[0][1].strip()}
    accounting = subprocess.run(["sacct", "--noheader", "--parsable2", "--jobs", job_id,
                                 "--format=JobIDRaw,State,ExitCode,ElapsedRaw"], capture_output=True, text=True, check=True)
    rows = [line.split("|") for line in accounting.stdout.splitlines() if line.strip()]
    jobs = [{"job_id": row[0], "state": row[1], "exit_code": row[2]} for row in rows if len(row) >= 3]
    main = next((job for job in jobs if job["job_id"] == job_id), jobs[0] if jobs else {})
    result = {"job_id": job_id, "source": "sacct", "state": main.get("state", "UNKNOWN"), "jobs": jobs}
    for row in rows:
        if row[0] == job_id and len(row) > 3 and row[3].isdigit():
            result["elapsed_seconds"] = int(row[3])
            break
    return result


def cancel_slurm(job_id):
    job_id = _job_id(job_id)
    result = subprocess.run(["scancel", job_id], capture_output=True, text=True, check=True)
    return {"job_id": job_id, "status": "cancel_requested", "stdout": result.stdout}


def launch_local(recipe_path, run_dir, resources=None, *, until="reconstruct", resume=True):
    """Launch a detached supervisor that persists the child's final exit status."""
    overrides = resources
    resources = _resources(resources)
    _command(recipe_path, run_dir, resources, until, resume)
    attempt = _attempt(run_dir, "local")
    snapshot, resources = _snapshot_recipe(recipe_path, attempt, overrides, local=True)
    progress_path = attempt / "progress.json"
    command = _command(snapshot, run_dir, resources, until, resume,
                       progress_path)
    record = {"kind": "local", "status": "launching", "created": _now(), "command": command,
              "attempt_dir": str(attempt), "status_path": str(attempt / "status.json"),
              "progress_path": str(progress_path),
              "log_path": str(attempt / "output.log"), "recipe_path": str(snapshot),
              "source_recipe_path": _path(recipe_path),
              "run_dir": _path(run_dir), "resources": resources, "until": until, "resume": resume}
    _write_json(record["status_path"], record)
    env = os.environ.copy()
    env.update(resource_environment(resources))
    # A local supervisor and its workflow share the launcher's application cap.
    env["NIT_LOCAL_LAUNCHER_PID"] = str(os.getpid())
    try:
        with open(record["log_path"], "ab", buffering=0) as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--supervise", record["status_path"]],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
        # The supervisor owns status.json from this point; avoid overwriting its updates.
        record.update(supervisor_pid=proc.pid, status="launched")
        _write_json(attempt / "launch.json", record)
    except OSError as exc:
        record.update(status="launch_failed", error=str(exc))
        _write_json(record["status_path"], record)
        raise
    return record


def poll_local(attempt_or_status_path):
    path = Path(attempt_or_status_path)
    if path.is_dir():
        path = path / "status.json"
    return json.loads(path.read_text(encoding="utf-8"))


def cancel_local(attempt_or_status_path):
    """Request termination of the supervisor and its workflow process group."""
    path = Path(attempt_or_status_path)
    if path.is_dir():
        path = path / "status.json"
    record = poll_local(path)
    if record["status"] in ("completed", "failed", "canceled", "launch_failed"):
        return record
    # A durable request closes the startup race before signal handlers exist.
    (path.parent / "cancel.requested").write_text(_now() + "\n", encoding="utf-8")
    if record["status"] == "launching" or not hasattr(os, "killpg"):
        return {**record, "status": "cancel_requested"}
    pid = record.get("supervisor_pid")
    if pid is None:
        pid = json.loads((path.parent / "launch.json").read_text())["supervisor_pid"]
    try:
        os.killpg(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        return {**record, "status": "not_running"}
    return {**record, "status": "cancel_requested"}


def _supervise(status_path):
    record = poll_local(status_path)
    if hasattr(os, "sched_setaffinity") and record.get("resources"):
        allowed = sorted(os.sched_getaffinity(0))[:record["resources"]["cpus"]]
        os.sched_setaffinity(0, allowed)
    canceled = False
    process = None
    def terminate(signum, frame):
        nonlocal canceled
        canceled = True
        if process is not None and process.poll() is None:
            process.terminate()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    cancel_path = Path(status_path).parent / "cancel.requested"
    if cancel_path.exists():
        record.update(status="canceled", exit_code=None, finished=_now())
        _write_json(status_path, record)
        return
    try:
        process = subprocess.Popen(record["command"], stdin=subprocess.DEVNULL)
        if canceled or cancel_path.exists():
            canceled = True
            process.terminate()
        record.update(status="running", pid=process.pid, supervisor_pid=os.getpid(), started=_now())
        _write_json(status_path, record)
        while True:
            # A cancel request may arrive after the startup check but before
            # status changes from launching to running. Poll the durable flag
            # as well as handling signals so that interval cannot lose it.
            if cancel_path.exists() and not canceled:
                canceled = True
                if process.poll() is None:
                    process.terminate()
            try:
                exit_code = process.wait(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                pass
        record.update(status="canceled" if canceled else ("completed" if exit_code == 0 else "failed"),
                      exit_code=exit_code, finished=_now())
    except BaseException as exc:
        record.update(status="failed", error=str(exc), finished=_now())
    _write_json(status_path, record)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--supervise":
        _supervise(sys.argv[2])
    else:
        raise SystemExit("Use neutron_imaging_tools.cli for workflow commands")
