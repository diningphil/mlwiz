"""CLI entrypoints for listing and stopping the experiments running on this machine."""

import argparse
import os
import shlex
import sys
import time
from datetime import timedelta
from typing import List, Optional

import psutil

STOP_TIMEOUT_SECONDS = 60


def _is_mlwiz_exp(cmdline: Optional[List[str]]) -> bool:
    """
    Tells whether a command line is ``python .../mlwiz-exp [arguments]``, which
    is what running ``mlwiz-exp`` becomes.
    """
    if not cmdline or len(cmdline) < 2:
        return False
    interpreter, script = map(os.path.basename, cmdline[:2])
    return interpreter.startswith("python") and script == "mlwiz-exp"


def active_experiments() -> List[psutil.Process]:
    """
    Finds the ``mlwiz-exp`` processes of the current user, oldest first.

    Returns:
        the processes, with the details to show in their ``info`` attribute
    """
    found = {
        process.pid: process
        for process in psutil.process_iter(
            ["ppid", "uids", "cmdline", "cwd", "create_time"]
        )
        if _is_mlwiz_exp(process.info["cmdline"])
        and process.info["uids"].real == os.getuid()
    }
    # In debug mode, the data loading workers are copies of the main process.
    main_processes = [p for p in found.values() if p.info["ppid"] not in found]
    return sorted(main_processes, key=lambda p: p.info["create_time"])


def ps_main():
    """
    Lists the active experiments.
    """
    argparse.ArgumentParser(
        prog="mlwiz-ps",
        description="List your experiments running on this machine.",
    ).parse_args()

    experiments = active_experiments()
    if not experiments:
        print("No active experiments.")
        return

    print(f"{'PID':>8}  {'RUNNING FOR':>16}  EXPERIMENT")
    for process in experiments:
        seconds = int(time.time() - process.info["create_time"])
        arguments = shlex.join(process.info["cmdline"][2:])
        print(
            f"{process.pid:>8}  {str(timedelta(seconds=seconds)):>16}  "
            f"{arguments} (in {process.info['cwd']})"
        )


def stop_main():
    """
    Stops the chosen experiments as Ctrl-C does, and waits until they end.
    """
    parser = argparse.ArgumentParser(
        prog="mlwiz-stop",
        description="Stop some of your experiments running on this machine. "
        "Launch them again to resume them.",
    )
    parser.add_argument(
        "pids",
        metavar="PID",
        nargs="+",
        type=int,
        help="an experiment to stop, as shown by mlwiz-ps",
    )
    pids = set(parser.parse_args().pids)

    experiments = [p for p in active_experiments() if p.pid in pids]
    unknown = pids - {p.pid for p in experiments}
    if unknown:
        parser.error(
            f"not an active experiment: {', '.join(map(str, sorted(unknown)))}. "
            "Run mlwiz-ps to list them. Nothing was stopped."
        )

    for process in experiments:
        print(f"Stopping {process.pid}...")
        process.terminate()

    deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    while running := pids & {p.pid for p in active_experiments()}:
        if time.monotonic() > deadline:
            sys.exit(
                f"Still running after {STOP_TIMEOUT_SECONDS} seconds: "
                f"{', '.join(map(str, sorted(running)))}."
            )
        time.sleep(0.5)
    print("Stopped.")
