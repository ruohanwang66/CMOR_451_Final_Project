"""Save and load result tables. Nothing else in the package writes files."""

import json
from pathlib import Path

import pandas as pd


def save_results(tables, folder):
    """Write each DataFrame as <name>.csv and any dict (e.g. design) as <name>.json."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    written = []

    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            path = folder / f"{name}.csv"
            table.to_csv(path, index=False)
        else:
            path = folder / f"{name}.json"
            path.write_text(json.dumps(table, indent=2, default=str))

        written.append(path)

    return written


def load_results(folder):
    """Inverse of save_results(): {name: DataFrame or dict}."""

    folder = Path(folder)
    tables = {path.stem: pd.read_csv(path) for path in sorted(folder.glob("*.csv"))}

    for path in sorted(folder.glob("*.json")):
        tables[path.stem] = json.loads(path.read_text())

    return tables
