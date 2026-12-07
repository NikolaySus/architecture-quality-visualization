"""Commands for the four task representations. Run from the repository root."""

import argparse
import json
from pathlib import Path

from . import task_cycle


def main():
    parser = argparse.ArgumentParser(description="Представления четырёх бенчмарков и их проверка")
    parser.add_argument(
        "--work",
        type=Path,
        default=task_cycle.DEFAULT_WORK,
        help="Каталог локальных снимков, пакетов и измерений",
    )
    parser.add_argument("command", choices=("prepare", "build", "evaluate", "report"))
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    from .task_report import report

    run = {
        "prepare": task_cycle.prepare,
        "build": task_cycle.build,
        "evaluate": task_cycle.evaluate,
        "report": report,
    }
    print(json.dumps(run[args.command](work), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
