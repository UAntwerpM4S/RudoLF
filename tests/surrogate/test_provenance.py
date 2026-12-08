"""
Dataset provenance: the generator records how a dataset was made (in every
.npz and next to the CSV); training logs it and stores it in the checkpoint.
Informational only: no effect on the data or the model.
"""

import torch
import pytest
import logging
import argparse
import numpy as np

from fw.surrogate.dataset import read_provenance
from surrogate_test_helpers import identity, synthetic_rows, train_tiny


def test_split_and_save_writes_provenance(tmp_path):
    """
    split_and_save stores the provenance in all three splits; the data itself is unchanged.
    """

    from fw.surrogate.generate_ship_data import split_and_save

    x, y, ep = synthetic_rows("confined_ukc", n_episodes=10, steps=20, seed=1)
    prov = {"seed": 1, "cli_settings": {"thrust_range": [0.0, 1.0]}}
    split_and_save(x, y, ep, str(tmp_path / "with"), identity("confined_ukc"), seed=1, provenance=prov)
    split_and_save(x, y, ep, str(tmp_path / "without"), identity("confined_ukc"), seed=1)
    for name in ("train", "val", "test"):
        assert read_provenance(tmp_path / f"with_{name}.npz") == prov
        assert read_provenance(tmp_path / f"without_{name}.npz") is None
        with np.load(tmp_path / f"with_{name}.npz") as a, np.load(tmp_path / f"without_{name}.npz") as b:
            for key in b.files:                                  # the data itself is identical
                assert np.array_equal(a[key], b[key])


def test_generation_provenance_contents():
    """
    generation_provenance records the CLI settings, ship, exercises and generator data version.
    """

    from fw.ships.ship_factory import ShipModel
    from fw.surrogate.generate_ship_data import generation_provenance
    from fw.surrogate.schema import provenance_metadata

    args = argparse.Namespace(samples=10, horizon=80.0, save="data/x.csv", workers=4, split=True,
                              bank_fraction=0.3, bank_band=[11.0, 40.0], straight_fraction=0.25,
                              bank_straight_fraction=0.15, bank_straight_band=[11.0, 40.0],
                              thrust_range=[0.0, 1.0], ship_model="TRIPOLI_38", configuration="full", seed=1)
    prov = generation_provenance(args, ShipModel.TRIPOLI_38, 35.0, n_episodes=9, n_rows=700)
    assert prov["ship_model"] == "TRIPOLI_38" and prov["configuration"] == "full"
    assert prov["cli_settings"]["thrust_range"] == [0.0, 1.0]
    assert prov["cli_settings"]["bank_straight_fraction"] == 0.15
    assert prov["rows"] == 700 and prov["episodes_with_rows"] == 9
    assert prov["exercise"].endswith(".tab")
    provenance_metadata(prov)                                    # JSON-serializable


def test_training_logs_and_stores_provenance(tmp_path, caplog):
    """
    Training stores the provenance of every file in the checkpoint and logs differing settings.
    """

    prov = {"created_utc": "x", "ship_model": "MYZAKO_37", "configuration": "confined",
            "cli_settings": {"seed": 1, "bank_straight_fraction": 0.0}}
    with caplog.at_level(logging.INFO):
        ckpt, (train, val, test) = train_tiny(tmp_path, "confined_ukc", provenance=prov)
    stored = torch.load(ckpt, weights_only=False)["data_provenance"]
    assert stored == {str(train): prov, str(val): prov, str(test): prov}
    assert any("generated" in r.getMessage() for r in caplog.records)


def test_combining_datasets_lists_differing_settings(tmp_path, caplog):
    """
    Two training datasets generated with different settings: training runs and names the differences.
    """

    from fw.surrogate import train_surrogate
    from surrogate_test_helpers import write_splits

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    pa = {"configuration": "confined", "cli_settings": {"seed": 1, "bank_straight_fraction": 0.0}}
    pb = {"configuration": "confined", "cli_settings": {"seed": 2, "bank_straight_fraction": 1.0}}
    sa = write_splits(a, "confined_ukc", seed=1, provenance=pa)
    sb = write_splits(b, "confined_ukc", seed=2, provenance=pb)
    with caplog.at_level(logging.INFO):
        train_surrogate.main(["--train-file", str(sa[0]), str(sb[0]), "--val-file", str(sa[1]), str(sb[1]),
                              "--test-file", str(sa[2]), str(sb[2]), "--epochs", "1", "--device", "cpu",
                              "--checkpoint", str(tmp_path / "m.pth")])
    msg = [r.getMessage() for r in caplog.records if "different settings" in r.getMessage()]
    assert msg and "bank_straight_fraction" in msg[0] and "seed" in msg[0]


def test_training_survives_malformed_provenance(tmp_path, caplog):
    """
    Provenance that is not a JSON object (or cli_settings that is not one) never stops training.
    """

    from fw.surrogate import train_surrogate
    from fw.surrogate.schema import NPZ_PROVENANCE_KEY
    from surrogate_test_helpers import write_splits

    train, val, test = write_splits(tmp_path, "confined_ukc", seed=3, provenance={"cli_settings": None})
    for path, raw in ((val, "[1, 2]"), (test, "{not json")):
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays[NPZ_PROVENANCE_KEY] = np.array(raw)
        np.savez(path, **arrays)
    with caplog.at_level(logging.WARNING):
        train_surrogate.main(["--train-file", str(train), "--val-file", str(val), "--test-file", str(test),
                              "--epochs", "1", "--device", "cpu", "--checkpoint", str(tmp_path / "m.pth")])
    assert (tmp_path / "m.pth").is_file()
    assert any("provenance" in r.getMessage() for r in caplog.records)


def test_rename_ship_model_in_checkpoint_and_dataset(tmp_path):
    """
    rename_ship_model changes only the stored ship model, keeps a .bak, and
    refuses a file whose ship model is not --from (unchanged).
    """

    import numpy as np
    import torch
    from fw.surrogate.rename_ship_model import main

    ckpt_path = tmp_path / "best.pth"
    torch.save({"ship_model": "TRIPOLI", "x_mean": [1.0, 2.0]}, ckpt_path)
    npz_path = tmp_path / "data.npz"
    np.savez(npz_path, X=np.arange(6.0).reshape(2, 3), ship_model=np.array("TRIPOLI"), scenario=np.array("full_env"))

    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt_path), str(npz_path)]) == 0
    ckpt = torch.load(ckpt_path, weights_only=False)
    assert ckpt == {"ship_model": "TRIPOLI_38", "x_mean": [1.0, 2.0]}
    with np.load(npz_path) as data:
        assert str(data["ship_model"]) == "TRIPOLI_38" and str(data["scenario"]) == "full_env"
        np.testing.assert_array_equal(data["X"], np.arange(6.0).reshape(2, 3))
    assert (tmp_path / "best.pth.bak").exists() and (tmp_path / "data.npz.bak").exists()

    before = ckpt_path.read_bytes()
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", "--no-backup", str(ckpt_path)]) == 1
    assert ckpt_path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pth", "best.pth.bak", "data.npz", "data.npz.bak"]


def test_rename_ship_model_expands_wildcards_itself(tmp_path):
    """
    Wildcards are expanded by the script (Windows shells do not); a pattern without matches is refused.
    """

    import torch
    from fw.surrogate.rename_ship_model import main

    for name in ("best_surrogate_tripoli_clean.pth", "best_surrogate_tripoli_full.pth"):
        torch.save({"ship_model": "TRIPOLI"}, tmp_path / name)
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", "--no-backup",
                 str(tmp_path / "best_surrogate_tripoli_*.pth")]) == 0
    for name in ("best_surrogate_tripoli_clean.pth", "best_surrogate_tripoli_full.pth"):
        assert torch.load(tmp_path / name, weights_only=False)["ship_model"] == "TRIPOLI_38"
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(tmp_path / "nothing_*.npz")]) == 1


def test_rename_keeps_the_original_backup_and_takes_bracket_paths(tmp_path):
    """
    An existing .bak is never overwritten (that file is refused); an existing
    path with brackets is used as it is, not as a wildcard.
    """

    import torch
    from fw.surrogate.rename_ship_model import main

    folder = tmp_path / "Proj [2025]"
    folder.mkdir()
    ckpt = folder / "best.pth"
    torch.save({"ship_model": "TRIPOLI"}, ckpt)
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt)]) == 0
    original_backup = (folder / "best.pth.bak").read_bytes()
    assert main(["--from", "TRIPOLI_38", "--to", "TRIPOLI_45", str(ckpt)]) == 1
    assert (folder / "best.pth.bak").read_bytes() == original_backup
    assert torch.load(ckpt, weights_only=False)["ship_model"] == "TRIPOLI_38"


def test_rename_reports_a_bad_file_and_continues(tmp_path, capsys):
    """
    A corrupt or non-dict checkpoint is reported; the other files are still renamed.
    """

    import torch
    from fw.surrogate.rename_ship_model import main

    (tmp_path / "a_corrupt.pth").write_bytes(b"not a checkpoint")
    torch.save([1, 2, 3], tmp_path / "b_list.pth")
    torch.save({"ship_model": "TRIPOLI"}, tmp_path / "c_good.pth")
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", "--no-backup", str(tmp_path / "*.pth")]) == 2
    assert torch.load(tmp_path / "c_good.pth", weights_only=False)["ship_model"] == "TRIPOLI_38"
    err = capsys.readouterr().err
    assert "a_corrupt.pth: could not be read" in err and "not a surrogate checkpoint" in err


def test_rename_failed_swap_leaves_no_backup_so_a_retry_works(tmp_path, monkeypatch):
    """
    If the swap fails, the file is unchanged and no .bak or temporary file
    stays behind, so the same command can simply be run again.
    """

    import torch
    from fw.surrogate import rename_ship_model
    from fw.surrogate.rename_ship_model import main

    ckpt = tmp_path / "best.pth"
    torch.save({"ship_model": "TRIPOLI"}, ckpt)
    before = ckpt.read_bytes()

    def refuse(*_args):
        """
        os.replace stand-in that fails like a locked target.
        """

        raise PermissionError("locked")

    monkeypatch.setattr(rename_ship_model.os, "replace", refuse)
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt)]) == 1
    assert ckpt.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["best.pth"]
    monkeypatch.undo()
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt)]) == 0
    assert torch.load(ckpt, weights_only=False)["ship_model"] == "TRIPOLI_38"


def test_rename_refuses_a_missing_ship_model_and_identical_names(tmp_path, capsys):
    """
    A file without a ship_model entry is refused by name; --from equal to --to is a usage error.
    """

    import torch
    from fw.surrogate.rename_ship_model import main

    torch.save({"x_mean": [1.0]}, tmp_path / "best.pth")
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", "--no-backup", str(tmp_path / "best.pth")]) == 1
    assert "no 'ship_model' entry" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--from", "TRIPOLI", "--to", "TRIPOLI", str(tmp_path / "best.pth")])


def test_rename_failed_backup_copy_leaves_no_partial_backup(tmp_path, monkeypatch):
    """
    A backup copy that fails halfway (e.g. a full disk) leaves no partial .bak
    that would refuse the retry.
    """

    import torch
    from pathlib import Path
    from fw.surrogate import rename_ship_model
    from fw.surrogate.rename_ship_model import main

    ckpt = tmp_path / "best.pth"
    torch.save({"ship_model": "TRIPOLI"}, ckpt)
    before = ckpt.read_bytes()

    def partial_copy(_src, dst):
        """
        shutil.copy2 stand-in that writes part of the file and then fails.
        """

        Path(dst).write_bytes(before[:10])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rename_ship_model.shutil, "copy2", partial_copy)
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt)]) == 1
    assert ckpt.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["best.pth"]
    monkeypatch.undo()
    assert main(["--from", "TRIPOLI", "--to", "TRIPOLI_38", str(ckpt)]) == 0
