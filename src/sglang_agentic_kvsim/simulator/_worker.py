from __future__ import annotations

import os
import pickle
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path


def _preload() -> None:
    from sglang_simulator.simulation.sglang.hook_bootstrap import install_simulator_runtime_hooks

    install_simulator_runtime_hooks()
    import_module("sglang.srt.managers.scheduler")
    import_module("sglang.srt.models.registry")


def _simulate(root: Path, index: int, dataset, config) -> None:
    from .hisim_hooks import run_hisim

    start = time.perf_counter()
    result = run_hisim(dataset, config)
    with (root / f"output_{index}.pkl").open("wb") as stream:
        pickle.dump(
            (*result, time.perf_counter() - start), stream, protocol=pickle.HIGHEST_PROTOCOL
        )


def main() -> int:
    root = Path(sys.argv[1])
    workers = int(sys.argv[2])
    with (root / "input.pkl").open("rb") as stream:
        dataset, configs = pickle.load(stream)
    _preload()
    pending = list(enumerate(configs))[::-1]
    running: dict[int, int] = {}
    failed = False
    while running or (pending and not failed):
        while pending and not failed and len(running) < workers:
            index, config = pending.pop()
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    _simulate(root, index, dataset, config)
                    code = 0
                except BaseException:
                    (root / f"error_{index}.txt").write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                    raise
                finally:
                    os._exit(code)
            running[pid] = index
        pid, status = os.wait()
        index = running.pop(pid)
        if os.WIFSIGNALED(status):
            (root / f"error_{index}.txt").write_text(
                f"Configuration {index} was killed by signal {os.WTERMSIG(status)}",
                encoding="utf-8",
            )
        failed = failed or status != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
