"""
Rename the ship model stored in surrogate checkpoints (.pth) and datasets (.npz):

    python -m fw.surrogate.rename_ship_model --from TRIPOLI --to TRIPOLI_38 \\
        fw/checkpoints/best_surrogate_tripoli_*.pth data/tripoli_*.npz

Wildcards (*, ?) are expanded here too, so the command also works in
Windows cmd / PowerShell; an argument that is an existing path is used as it
is (e.g. a folder with brackets in its name). Only the ship_model entry
changes. A file whose stored ship model is not --from is refused (nothing is
written), so a run can be repeated safely. Each file is replaced atomically;
the original is kept as <file>.bak unless --no-backup is given, and a file
whose <file>.bak already exists is refused (a second rename never overwrites
the original backup). A file that cannot be read is reported and the others
are still processed. The exit status is 1 if any file was refused, else 0.
"""

import os
import sys
import glob
import shutil
import argparse

import numpy as np

from pathlib import Path
from typing import List, Optional, Sequence
from fw.ships.ship_factory import ShipModel
from fw.surrogate.schema import NPZ_SHIP_MODEL_KEY

CHECKPOINT_SHIP_MODEL_KEY = "ship_model"


def _replace(path: Path, write, backup: bool) -> None:
    """
    Write the new content with `write(tmp_path)` and swap it in; keep <path>.bak if
    `backup`. On failure the file, and any existing backup, are left as they were.
    """

    tmp = path.with_name(path.name + ".renaming" + path.suffix)
    bak = path.with_name(path.name + ".bak")
    if backup and bak.exists():
        raise ValueError(f"{path}: backup {bak.name} already exists (an earlier rename's original?); "
                         f"move it away or use --no-backup.")
    made_backup = False
    try:
        write(tmp)
        if backup:
            made_backup = True      # bak did not exist above, so even a partial copy is this call's
            shutil.copy2(path, bak)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        if made_backup:
            bak.unlink(missing_ok=True)     # the original is still in place
        raise


def rename_checkpoint(path: Path, old: str, new: str, backup: bool = True) -> None:
    """
    Set a checkpoint's ship_model from `old` to `new`.

    Raises:
        ValueError: Not a checkpoint dict, or its ship_model is missing or not `old`.
    """

    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path}: not a surrogate checkpoint (a {type(ckpt).__name__}, not a dict).")
    if CHECKPOINT_SHIP_MODEL_KEY not in ckpt:
        raise ValueError(f"{path}: no {CHECKPOINT_SHIP_MODEL_KEY!r} entry; left unchanged.")
    stored = str(ckpt[CHECKPOINT_SHIP_MODEL_KEY])
    if stored != old:
        raise ValueError(f"{path}: ship_model is {stored!r}, not {old!r}; left unchanged.")
    ckpt[CHECKPOINT_SHIP_MODEL_KEY] = new
    _replace(path, lambda tmp: torch.save(ckpt, tmp), backup)


def rename_dataset(path: Path, old: str, new: str, backup: bool = True) -> None:
    """
    Set a dataset's ship_model identity entry from `old` to `new` (other arrays unchanged).

    Raises:
        ValueError: If the dataset's ship_model is missing or not `old`.
    """

    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if NPZ_SHIP_MODEL_KEY not in arrays:
        raise ValueError(f"{path}: no {NPZ_SHIP_MODEL_KEY!r} entry; left unchanged.")
    stored = str(arrays[NPZ_SHIP_MODEL_KEY])
    if stored != old:
        raise ValueError(f"{path}: ship_model is {stored!r}, not {old!r}; left unchanged.")
    arrays[NPZ_SHIP_MODEL_KEY] = np.array(new)

    def write(tmp: Path) -> None:
        """
        Save the arrays compressed to `tmp` (np.savez adds no suffix to an open file).
        """

        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)

    _replace(path, write, backup)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Command-line entry point.

    Returns:
        The number of files (and patterns without a match) refused.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="old", required=True, choices=[m.name for m in ShipModel])
    parser.add_argument("--to", dest="new", required=True, choices=[m.name for m in ShipModel])
    parser.add_argument("--no-backup", action="store_true", help="do not keep <file>.bak")
    parser.add_argument("files", nargs="+", help=".pth checkpoints and/or .npz datasets (wildcards allowed)")
    args = parser.parse_args(argv)
    if args.old == args.new:
        parser.error("--from and --to are the same ship model.")

    refused: List[str] = []
    paths: List[Path] = []
    for pattern in args.files:
        if not Path(pattern).exists() and any(char in pattern for char in "*?["):
            matches = sorted(glob.glob(pattern))
            if not matches:
                refused.append(f"{pattern}: no matching file.")
                print(refused[-1], file=sys.stderr)
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(pattern))
    for path in paths:
        try:
            if path.suffix == ".pth":
                rename_checkpoint(path, args.old, args.new, backup=not args.no_backup)
            elif path.suffix == ".npz":
                rename_dataset(path, args.old, args.new, backup=not args.no_backup)
            else:
                raise ValueError(f"{path}: not a .pth checkpoint or .npz dataset.")
            print(f"{path}: {args.old} -> {args.new}")
        except Exception as exc:     # report the file, go on with the others
            message = str(exc) if isinstance(exc, (ValueError, OSError)) else \
                f"{path}: could not be read ({type(exc).__name__}: {exc})."
            refused.append(message)
            print(message, file=sys.stderr)
    return len(refused)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
