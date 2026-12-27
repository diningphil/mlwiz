"""
Tests for ``mlwiz-ps`` and ``mlwiz-stop`` in :mod:`mlwiz.active_experiments`.

They use real processes, which look like ``mlwiz-exp`` but only sleep. Other
experiments may be running on the same machine, and are never stopped.
"""

from __future__ import annotations

import os
import subprocess
import sys

import psutil
import pytest

from mlwiz import active_experiments

# Like MLWiz in debug mode, with a data loading worker.
FAKE_MLWIZ_EXP = """
import multiprocessing, signal, time
signal.signal(signal.SIGTERM, signal.default_int_handler)
fork = multiprocessing.get_context("fork")
fork.Process(target=time.sleep, args=(60,), daemon=True).start()
print("ready", flush=True)
time.sleep(60)
"""


@pytest.fixture
def launch(tmp_path):
    """Provide a function that launches a fake experiment and returns its PID."""
    script = tmp_path / "mlwiz-exp"
    script.write_text(FAKE_MLWIZ_EXP)
    processes = []

    def _launch(config_file):
        """Launch a fake experiment, and wait until it is running."""
        process = subprocess.Popen(
            [sys.executable, str(script), "--config-file", config_file],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        processes.append(process)
        process.stdout.readline()
        return process.pid

    yield _launch
    for process in processes:
        process.terminate()
        process.communicate()


def _stop(monkeypatch, *pids):
    """Run ``mlwiz-stop`` with the given PIDs."""
    monkeypatch.setattr("sys.argv", ["mlwiz-stop", *map(str, pids)])
    active_experiments.stop_main()


def _active_pids():
    """Return the PIDs of the active experiments."""
    return {process.pid for process in active_experiments.active_experiments()}


@pytest.mark.parametrize(
    "cmdline, expected",
    [
        (["/venv/bin/python3.12", "/venv/bin/mlwiz-exp", "--debug"], True),
        (["python", "/venv/bin/mlwiz-data"], False),
        (["python", "other.py", "mlwiz-exp"], False),
        (["uv", "run", "mlwiz-exp"], False),
        (["vim", "mlwiz-exp"], False),
        (["python"], False),
        ([], False),
        (None, False),
    ],
)
def test_only_mlwiz_exp_processes_are_experiments(cmdline, expected):
    """Programs that only mention ``mlwiz-exp`` are not experiments."""
    assert active_experiments._is_mlwiz_exp(cmdline) is expected


def test_ps_shows_each_experiment_once(launch, tmp_path, monkeypatch, capsys):
    """``mlwiz-ps`` shows how to recognize and relaunch each experiment."""
    first, second = launch("first.yml"), launch("second config.yml")

    monkeypatch.setattr("sys.argv", ["mlwiz-ps"])
    active_experiments.ps_main()

    lines = capsys.readouterr().out.splitlines()
    shown = [line.split() for line in lines if str(tmp_path) in line]
    assert [int(line[0]) for line in shown] == [first, second]
    assert " ".join(shown[0][2:]) == f"--config-file first.yml (in {tmp_path})"
    assert "'second config.yml'" in " ".join(shown[1])


def test_ps_without_experiments(monkeypatch, capsys):
    """``mlwiz-ps`` says that nothing is running."""
    monkeypatch.setattr(active_experiments, "active_experiments", list)
    monkeypatch.setattr("sys.argv", ["mlwiz-ps"])
    active_experiments.ps_main()
    assert capsys.readouterr().out == "No active experiments.\n"


def test_stop_ends_only_the_chosen_experiment(launch, monkeypatch, capsys):
    """``mlwiz-stop`` returns when the experiment has ended."""
    first, second = launch("first.yml"), launch("second.yml")
    _stop(monkeypatch, first)
    assert _active_pids() & {first, second} == {second}
    assert capsys.readouterr().out == f"Stopping {first}...\nStopped.\n"


def test_stop_rejects_other_processes(launch, monkeypatch, capsys):
    """If a PID is not an experiment, nothing is stopped."""
    experiment = launch("config.yml")
    with pytest.raises(SystemExit) as error:
        _stop(monkeypatch, experiment, os.getpid())
    assert error.value.code == 2
    assert f"not an active experiment: {os.getpid()}." in capsys.readouterr().err
    assert experiment in _active_pids()


def test_stop_reports_experiments_that_do_not_end(launch, monkeypatch):
    """``mlwiz-stop`` fails if an experiment is still running at the timeout."""
    experiment = launch("config.yml")
    monkeypatch.setattr(psutil.Process, "terminate", lambda self: None)
    monkeypatch.setattr(active_experiments, "STOP_TIMEOUT_SECONDS", 0)
    with pytest.raises(SystemExit, match=f"Still running .*: {experiment}"):
        _stop(monkeypatch, experiment)
