import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings
from app.graph import Runtime


@pytest.fixture()
def runtime(tmp_path):
    settings = load_settings(data_dir=tmp_path / "runtime", queue_backend="sync")
    return Runtime(settings)


def run_task(runtime, task, budgets=None):
    run_id = runtime.create_run(task, budgets)
    return run_id, runtime.execute_run(run_id)
