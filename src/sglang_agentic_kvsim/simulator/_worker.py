from __future__ import annotations

import pickle
import sys
from pathlib import Path

from .hisim_hooks import run_hisim


def main() -> None:
    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    with input_path.open("rb") as stream:
        dataset, config = pickle.load(stream)
    result = run_hisim(dataset, config)
    with output_path.open("wb") as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
