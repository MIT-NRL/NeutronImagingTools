"""Execution is explicit, quoted, and retains submission/attempt records."""
import json
import shlex
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from neutron_imaging_tools import execution
from neutron_imaging_tools.workflow import default_recipe, save_recipe


def test_slurm_render_quoting_resources_and_dry_run(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe $(touch PWNED) with space.json"
    save_recipe(default_recipe(), recipe)
    run = tmp_path / "run's outputs"
    resources = {"cpus": 8, "gpus": 0, "memory_gb": 24, "walltime": "01:20:00",
                 "partition": "mit_normal", "account": "science", "python": "/my env/bin/python"}
    script = execution.render_slurm_script(recipe, run, resources)
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --mem=24G" in script
    assert "--gres" not in script
    command = shlex.split(script.splitlines()[-1])
    assert command[0] == resources["python"]
    assert command[4] == str(recipe.resolve())
    assert command[6] == str(run.resolve())
    monkeypatch.setattr(execution.subprocess, "run", Mock(side_effect=AssertionError("must not submit")))
    record = execution.submit_slurm(recipe, run, resources, dry_run=True)
    assert record["job_id"] is None
    assert record["status"] == "dry_run"
    assert "--progress-file" in open(record["script_path"]).read()
    assert json.loads(open(record["status_path"]).read())["command"][0] == "sbatch"
    assert not (tmp_path / "PWNED").exists()
    changed = default_recipe()
    changed["geometry"]["roll_deg"] = 20
    save_recipe(changed, recipe)
    assert json.loads(open(record["recipe_path"]).read())["geometry"]["roll_deg"] == 0


def test_typed_gpu_request(tmp_path):
    recipe, run = tmp_path / "recipe.json", tmp_path / "run"
    typed = execution.render_slurm_script(recipe, run, {"gpu_type": "h200", "gpus": 2})
    assert "#SBATCH --gres=gpu:h200:2" in typed
    generic = execution.render_slurm_script(recipe, run)
    assert "#SBATCH --gres=gpu:1" in generic


def test_allowed_gpu_types_use_earliest_accepted_scheduler_estimate(tmp_path, monkeypatch):
    def estimate(command, *, input, **_options):
        assert command == ["sbatch", "--test-only"]
        if "--gres=gpu:h100:1" in input:
            return subprocess.CompletedProcess(command, 1, "", "Requested node configuration is not available")
        if "--gres=gpu:h200:1" in input:
            return subprocess.CompletedProcess(command, 0, "", "Job 0 to start at 2026-12-02T13:05:00")
        assert "--gres=gpu:l40s:1" in input
        return subprocess.CompletedProcess(command, 0, "", "Job 0 to start at 2026-12-02T13:10:00")

    monkeypatch.setattr(execution.subprocess, "run", estimate)
    recipe = tmp_path / "recipe.json"
    choices = ("l40s", "h100", "h200")
    assert execution.choose_slurm_gpu_type(recipe, tmp_path, {}, choices) == "h200"
    assert execution.choose_slurm_gpu_type(recipe, tmp_path, {}, ("h100",)) == "h100"
    assert execution.choose_slurm_gpu_type(recipe, tmp_path, {}, ()) is None


@pytest.mark.parametrize("resources", [{"partition": "normal\n#SBATCH --exclusive"}, {"account": "$(id)"},
                                       {"gpus": -1}, {"cpus": 0}, {"walltime": "1; echo oops"}, {"gpu": 1}])
def test_invalid_resources_rejected(resources, tmp_path):
    with pytest.raises(ValueError):
        execution.render_slurm_script(tmp_path / "recipe.json", tmp_path / "run", resources)


def test_submission_and_accounting_are_argument_lists(tmp_path, monkeypatch):
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "12345;cluster\n", ""))
    monkeypatch.setattr(execution.subprocess, "run", runner)
    record = execution.submit_slurm(tmp_path / "recipe.json", tmp_path / "run")
    assert record["job_id"] == "12345"
    assert runner.call_args.args[0][:2] == ["sbatch", "--parsable"]
    runner.side_effect = [subprocess.CompletedProcess([], 0, "", ""),
                          subprocess.CompletedProcess([], 0, "12345|COMPLETED|0:0\n12345.batch|COMPLETED|0:0\n", "")]
    status = execution.poll_slurm("12345")
    assert status["state"] == "COMPLETED"
    assert status["source"] == "sacct"
    runner.side_effect = [subprocess.CompletedProcess([], 1, "", "slurm_load_jobs error: Invalid job id specified"),
                          subprocess.CompletedProcess([], 0, "12345|COMPLETED|0:0|18\n", "")]
    finished = execution.poll_slurm("12345")
    assert finished["state"] == "COMPLETED"
    assert finished["elapsed_seconds"] == 18
    runner.side_effect = [subprocess.CompletedProcess([], 1, "", "Unable to contact controller")]
    with pytest.raises(subprocess.CalledProcessError):
        execution.poll_slurm("12345")
    runner.side_effect = None
    execution.cancel_slurm("12345")
    assert runner.call_args.args[0] == ["scancel", "12345"]
    with pytest.raises(ValueError):
        execution.cancel_slurm("12345;rm -rf /tmp")


def test_submission_failure_persists_attempt(tmp_path, monkeypatch):
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    monkeypatch.setattr(execution.subprocess, "run", Mock(side_effect=FileNotFoundError("sbatch")))
    with pytest.raises(FileNotFoundError):
        execution.submit_slurm(tmp_path / "recipe.json", tmp_path / "run")
    records = list((tmp_path / "run" / "attempts").glob("*/status.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["status"] == "submission_failed"


def test_execution_defaults_to_saved_recipe_resources(tmp_path):
    recipe = default_recipe()
    recipe["execution"].update(cpus=3, gpus=0, memory_gb=7)
    path = save_recipe(recipe, tmp_path / "recipe.json")
    attempt = execution.submit_slurm(path, tmp_path / "run", dry_run=True)
    assert attempt["resources"]["cpus"] == 3
    script = open(attempt["script_path"]).read()
    assert "#SBATCH --cpus-per-task=3" in script
    assert "#SBATCH --mem=7G" in script
    assert "--gres" not in script


def test_local_supervisor_persists_final_exit_status(tmp_path, monkeypatch):
    from neutron_imaging_tools import resources
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 2, 'memory_gb': 2})
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    monkeypatch.setattr(execution, "_command", lambda *args: [sys.executable, "-c", "print('workflow test'); raise SystemExit(7)"])
    record = execution.launch_local(tmp_path / "recipe.json", tmp_path / "run", {"gpus": 0})
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = execution.poll_local(record["status_path"])
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert status["status"] == "failed"
    assert status["exit_code"] == 7
    assert "workflow test" in open(record["log_path"]).read()
    assert execution.cancel_local(record["status_path"])["status"] == "failed"


def test_local_immediate_cancel_closes_startup_race(tmp_path, monkeypatch):
    from neutron_imaging_tools import resources
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 2, 'memory_gb': 2})
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    monkeypatch.setattr(execution, "_command", lambda *args: [sys.executable, "-c", "import time; time.sleep(30)"])
    record = execution.launch_local(tmp_path / "recipe.json", tmp_path / "run", {"gpus": 0})
    assert execution.cancel_local(record["status_path"])["status"] == "cancel_requested"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = execution.poll_local(record["status_path"])
        if status["status"] == "canceled":
            break
        time.sleep(0.05)
    assert status["status"] == "canceled"


def test_supervisor_observes_durable_cancel_after_startup_checks(tmp_path, monkeypatch):
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps({"status": "launching", "command": ["unused"]}))
    process = Mock(pid=123)
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired(["unused"], .2), -15]
    monkeypatch.setattr(execution.subprocess, "Popen", Mock(return_value=process))
    write = execution._write_json
    def write_and_cancel(path, record):
        write(path, record)
        if record["status"] == "running":
            (tmp_path / "cancel.requested").write_text("cancel")
    monkeypatch.setattr(execution, "_write_json", write_and_cancel)
    monkeypatch.setattr(execution.signal, "signal", Mock())
    execution._supervise(status_path)
    assert json.loads(status_path.read_text())["status"] == "canceled"
    process.terminate.assert_called_once()


def test_cli_termination_uses_checkpoint_cancellation(tmp_path, monkeypatch):
    import signal
    from neutron_imaging_tools import cli, workflow_runner, resources
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 2, 'memory_gb': 2})
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    original = signal.getsignal(signal.SIGTERM)
    def terminate_recipe(*args, **kwargs):
        assert not kwargs["cancel_event"].is_set()
        signal.raise_signal(signal.SIGTERM)
        assert kwargs["cancel_event"].is_set()
        return {"state": "canceled"}
    monkeypatch.setattr(workflow_runner, "run_recipe", terminate_recipe)
    assert cli.main(["run", str(tmp_path / "recipe.json"), "--run-dir", str(tmp_path)]) == 0
    assert signal.getsignal(signal.SIGTERM) is original


def test_cli_progress_reports_only_committed_slices_and_finishes(tmp_path, monkeypatch):
    from neutron_imaging_tools import cli, workflow_runner

    recipe = tmp_path / "recipe.json"
    progress = tmp_path / "progress.json"
    save_recipe(default_recipe(), recipe)

    def run(*_args, **kwargs):
        kwargs["progress"](0.4, "RWLS iteration 1/4")
        assert json.loads(progress.read_text()) == {
            "fraction": 0.4, "message": "RWLS iteration 1/4", "blocks": [],
        }
        kwargs["progress"](0.45, "Slices 2:3 · LEAP RWLS iteration 2/4")
        assert json.loads(progress.read_text())["message"].endswith("iteration 2/4")
        kwargs["checkpoint"]("chunk-fixture", 2, 3)
        assert json.loads(progress.read_text())["blocks"] == [["chunk-fixture", 2, 3]]
        return {"stage": "reconstruction-fixture"}

    monkeypatch.setattr(workflow_runner, "run_recipe", run)
    assert cli.main(["run", str(recipe), "--run-dir", str(tmp_path), "--progress-file", str(progress)]) == 0
    assert json.loads(progress.read_text()) == {
        "fraction": 1.0, "message": "Workflow complete", "blocks": [["chunk-fixture", 2, 3]],
    }


def test_prepare_worker_uses_allocation_before_stage_headroom_checks(tmp_path, monkeypatch):
    from neutron_imaging_tools import cli, resources, workflow_runner

    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {
        'cpus': 2, 'memory_gb': 0, 'allocation_bytes': 4 * 1024**3,
    })
    path = save_recipe(default_recipe(), tmp_path / 'recipe.json')
    monkeypatch.setattr(workflow_runner, 'run_recipe', Mock(return_value={}))
    monkeypatch.setattr(execution.subprocess, 'Popen', Mock(return_value=Mock(pid=123)))
    record = execution.launch_local(path, tmp_path / 'run', until='prepare')
    assert record['resources']['memory_gb'] == 4
    assert record["command"][-2:] == ["--progress-file", record["progress_path"]]
    assert cli.main(record['command'][3:]) == 0
    workflow_runner.run_recipe.assert_called_once()
    assert cli.main(['run', str(path), '--run-dir', str(tmp_path / 'run')]) == 0
    assert workflow_runner.run_recipe.call_count == 2


def test_local_caps_before_snapshot_and_exports_all_pools(tmp_path, monkeypatch):
    from neutron_imaging_tools import resources
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: {'cpus': 2, 'memory_gb': 3})
    path = save_recipe(default_recipe(), tmp_path / 'recipe.json')
    popen = Mock(return_value=Mock(pid=123))
    monkeypatch.setattr(execution.subprocess, 'Popen', popen)
    record = execution.launch_local(path, tmp_path / 'run', {'cpus': 8, 'memory_gb': 20, 'gpus': 0}, until='prepare', resume=False)
    assert record['resources']['cpus'] == 2
    assert record['resources']['memory_gb'] == 3
    assert record['until'] == 'prepare' and record['resume'] is False
    frozen = json.loads(open(record['recipe_path']).read())
    assert frozen['execution']['cpus'] == 2
    assert frozen['execution']['memory_gb'] == 3
    for name in resources._THREAD_VARIABLES:
        assert popen.call_args.kwargs['env'][name] == '2'
    slurm = execution.submit_slurm(path, tmp_path / 'run', {'cpus': 8, 'memory_gb': 20, 'gpus': 0}, until='prepare', dry_run=True)
    assert slurm['resources']['cpus'] == 8 and slurm['resources']['memory_gb'] == 20
    assert slurm['until'] == 'prepare'
    assert '--until prepare' in open(slurm['script_path']).read()


@pytest.mark.parametrize("models,features", [([], ""), (["h100", "h200"], "node17|node34")])
def test_flexible_gpu_submission_keeps_one_verified_job(tmp_path, monkeypatch, models, features):
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "sinfo":
            out = ("gpu|node17|gpu:h100:4|node17,rocky8\n"
                   "gpu|node34-c1|gpu:h200:8(S:0-1)|node34,rocky8\n"
                   "gpu|node41|gpu:l40s:4|node41,rocky8\n"
                   "gpu|node42|gpu:h200:1|node42,rocky8\n"
                   "gpu|node56|gpu:h100:4,gpu:l4:4|node56,rocky8\n")
        elif command[0] == "sbatch":
            out = "12345"
        elif command[1] == "show":
            out = f"JobId=12345 JobState=PENDING Features={features or '(null)'} TresPerNode=gres/gpu:2"
        else:
            out = ""
        return subprocess.CompletedProcess(command, 0, out, "")

    monkeypatch.setattr(execution.subprocess, "run", run)
    record = execution.submit_slurm(tmp_path / "recipe.json", tmp_path,
                                    {"gpu_types": models, "partition": "gpu", "gpus": 2})
    assert record["status"] == "submitted"
    assert json.loads(open(record["recipe_path"]).read())["execution"]["gpu_types"] == models
    assert "#SBATCH --hold" in open(record["script_path"]).read()
    assert sum(command[0] == "sbatch" for command in commands) == 1
    assert commands[-3] == ["scontrol", "update", "JobId=12345", "Gres=gpu:2", f"Features={features}"]
    assert commands[-1] == ["scontrol", "release", "12345"]


def test_unverified_gpu_request_is_never_released(tmp_path, monkeypatch):
    save_recipe(default_recipe(), tmp_path / "recipe.json")
    runner = Mock(side_effect=[
        subprocess.CompletedProcess([], 0, "789", ""),
        subprocess.CompletedProcess([], 0, "", ""),
        subprocess.CompletedProcess([], 0, "JobId=789 JobState=PENDING Features=(null) TresPerNode=gres/gpu:l40s:2", ""),
        subprocess.CompletedProcess([], 0, "", ""),
    ])
    monkeypatch.setattr(execution.subprocess, "run", runner)
    with pytest.raises(RuntimeError, match="did not retain"):
        execution.submit_slurm(tmp_path / "recipe.json", tmp_path, {"gpu_types": [], "gpus": 2})
    assert runner.call_args.args[0] == ["scancel", "--state=PENDING", "789"]


@pytest.mark.parametrize("until", ["prepare", "reconstruct"])
def test_notification_email_only_in_opted_in_job_script(tmp_path, until, monkeypatch):
    address = "user+jobs@example.org"
    monkeypatch.setenv("NIT_SLURM_EMAIL", address)
    path = save_recipe(default_recipe(), tmp_path / "recipe.json")
    plain = execution.submit_slurm(path, tmp_path, dry_run=True, until=until)
    assert "--mail-" not in open(plain["script_path"]).read()
    job = execution.submit_slurm(path, tmp_path, dry_run=True, until=until, mail_user=address)
    script = open(job["script_path"]).read()
    assert f"#SBATCH --mail-user={address}\n" in script
    assert "#SBATCH --mail-type=BEGIN,END,FAIL\n" in script
    assert address not in open(job["recipe_path"]).read()
    assert address not in json.dumps(job)


@pytest.mark.parametrize("bad", ["", "bad", "a@b.org,c@d.org", "a@b.org\n#SBATCH --exclusive", "a@b.org --hold"])
def test_invalid_notification_address_rejected_before_submission(tmp_path, bad):
    with pytest.raises(ValueError, match="email address"):
        execution.submit_slurm(tmp_path / "recipe.json", tmp_path, mail_user=bad)
    assert not (tmp_path / "attempts").exists()


def test_replacement_policy_stays_out_of_recipe(tmp_path, monkeypatch):
    path = save_recipe(default_recipe(), tmp_path / "recipe.json")
    policy = {"exclude_nodes": ["node3", "node4"], "replaces": "123"}
    receipt = execution.submit_slurm(path, tmp_path, policy, dry_run=True)
    assert receipt["replaces"] == "123"
    assert "#SBATCH --exclude=node3,node4\n" in open(receipt["script_path"]).read()
    assert not set(policy).intersection(json.load(open(receipt["recipe_path"]))["execution"])
    for nodes in ("node3", ["node3\n#SBATCH --hold"], [None]):
        with pytest.raises(ValueError, match="exclusion"):
            execution.submit_slurm(path, tmp_path, {"exclude_nodes": nodes}, dry_run=True)
    runner = Mock(side_effect=[subprocess.CompletedProcess([], 0, "", ""),
                               subprocess.CompletedProcess([], 0, "123|NODE_FAIL|1:0|15|node4\n", "")])
    monkeypatch.setattr(execution.subprocess, "run", runner)
    status = execution.poll_slurm("123")
    assert (status["node_list"], status["exit_code"]) == ("node4", "1:0")


def test_terminal_queue_row_waits_for_parent_accounting(monkeypatch):
    queued = subprocess.CompletedProcess([], 0, "123|NODE_FAIL|node4\n", "")
    runner = Mock(side_effect=[
        queued, subprocess.CompletedProcess([], 0, "123.batch|FAILED|1:0|10|node4\n", ""),
        queued, subprocess.CompletedProcess([], 0, "123|NODE_FAIL|1:0|10|node4\n", ""),
    ])
    monkeypatch.setattr(execution.subprocess, "run", runner)
    assert execution.poll_slurm("123")["state"] == "UNKNOWN"
    assert execution.poll_slurm("123")["node_list"] == "node4"


@pytest.mark.parametrize("state,runtime,seconds", [
    ("PENDING", "00:00", 0), ("RUNNING", "22:13", 1333),
    ("RUNNING", "03:02:01", 10921), ("RUNNING", "1-00:02:03", 86523),
    ("RUNNING", "N/A", None),
])
def test_live_slurm_runtime_excludes_queue_delay(monkeypatch, state, runtime, seconds):
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, f"123|{state}|{runtime}|node4\n", ""))
    monkeypatch.setattr(execution.subprocess, "run", runner)
    result = execution.poll_slurm("123")
    assert "--format=%i|%T|%M|%R" in runner.call_args.args[0]
    assert result.get("elapsed_seconds") == seconds
    assert result["jobs"][0]["reason"] == "node4"
