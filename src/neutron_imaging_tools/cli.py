"""Command-line entry point for reproducible NIT workflows."""
from __future__ import annotations

import argparse
import json
import signal
import threading
import time


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nit-workflow")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run or resume a saved workflow recipe")
    run.add_argument("recipe")
    run.add_argument("--run-dir", required=True)
    run.add_argument("--until", choices=("prepare", "reconstruct"), default="reconstruct")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--progress-file")
    inspect = commands.add_parser("inspect", help="List completed checkpoint stages")
    inspect.add_argument("store")
    inspect.add_argument("--verify-data", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        from pathlib import Path
        from .resources import resource_context, resolve_local_resources
        # Read the resource request before importing numerical workflow modules.
        request = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
        resources = resolve_local_resources(request["execution"], process_cap=True)
        cancel_event = threading.Event()
        from .execution import _write_json

        progress_path = Path(args.progress_file) if args.progress_file else None
        telemetry = {"fraction": 0.0, "message": "Starting workflow", "blocks": []}
        last_write = 0.0

        def publish(force=False):
            nonlocal last_write
            now = time.monotonic()
            if progress_path is not None and (force or now - last_write >= 0.5):
                _write_json(progress_path, telemetry)
                last_write = now

        def progress(fraction, message):
            telemetry.update(fraction=max(telemetry["fraction"], fraction), message=message)
            # Do not hide a short step or leave "Starting LEAP" on screen
            # throughout the first long solver iteration.
            publish(force=" iteration " in message)

        def checkpoint(name, start, stop):
            telemetry["blocks"].append([name, start, stop])
            publish(force=True)
        previous = {}
        # Detached local cancellation and Slurm termination must reach the
        # checkpoint-aware cancellation path and persist a final run status.
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous[signum] = signal.signal(signum, lambda *_: cancel_event.set())
        try:
            with resource_context(resources):
                from .workflow_runner import run_recipe
                result = run_recipe(args.recipe, run_dir=args.run_dir, until=args.until,
                                    resume=not args.no_resume, cancel_event=cancel_event,
                                    **({"progress": progress, "checkpoint": checkpoint} if progress_path else {}))
                if progress_path:
                    telemetry.update(fraction=1.0, message="Workflow complete")
                    publish(force=True)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    else:
        from .workflow import StageStore
        store = StageStore(args.store)
        result = store.list_stages()
        if args.verify_data:
            for stage in result:
                store.open_stage(stage["name"], verify_data=True)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
