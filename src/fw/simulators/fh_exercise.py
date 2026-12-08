"""
FH exercise (.tab) files, built on the fly from the scenario name.

All RL exercises share one template; only the ship lines (shi, oev) depend on
the ship model, and the scenario decides which of the wind and current data
lines are active (a disabled line is commented out with "**"). The tide line
always stays active.

    fh_scenario         wind   current
    windcurrent         yes    yes
    windnocurrent       yes    no
    nowindnocurrent     no     no

write_exercise() writes DDShip_<ship>_scenario_<fh_scenario>.tab into FH's
exercise folder (the relative data paths in the file need that folder) and
overwrites an existing file of that name.
"""

import os
import uuid

from pathlib import Path
from typing import Dict, Tuple, Union

from fw.ships.ship_factory import ShipModel

# FH exercise folder, relative to SIMEXE_REPO_FOLDER.
EXERCISE_SUBDIR = "database/areas/ScheldeSaeftinge_23_002/invoer/tra"

# Scenario name -> (wind, current).
FH_SCENARIOS: Dict[str, Tuple[bool, bool]] = {
    "windcurrent": (True, True),
    "windnocurrent": (True, False),
    "nowindnocurrent": (False, False),
}

COMMENT_PREFIX = "**"
WIND_SUFFIX = ".wind.v30.xml"
CURRENT_SUFFIX = ".current.v30.xml"

_MYZAKO_OEV = "d2b_inl.inv"
_TRIPOLI_OEV = "Norrbin_0.5T.inv"

# Ship model -> (exercise name part, shi file, oev file).
_SHIP_LINES: Dict[ShipModel, Tuple[str, str, str]] = {
    ShipModel.MYZAKO_DEFAULT: ("myzako_default", "myzako_6DOF_34_3layers.shi", _MYZAKO_OEV),
    ShipModel.MYZAKO_29: ("myzako_29", "myzako_6DOF_29.shi", _MYZAKO_OEV),
    ShipModel.MYZAKO_37: ("myzako_37", "myzako_6DOF_37.shi", _MYZAKO_OEV),
    ShipModel.TRIPOLI: ("tripoli_default", "deseo_5layers_25.shi", _TRIPOLI_OEV),
    ShipModel.TRIPOLI_38: ("tripoli_38", "deseo_5layers_38.shi", _TRIPOLI_OEV),
    ShipModel.TRIPOLI_45: ("tripoli_45", "deseo_5layers_45.shi", _TRIPOLI_OEV),
}

_WIND_LINE = "data,..\\win\\SW5" + WIND_SUFFIX
_CURRENT_LINE = "data,..\\sne\\Duplex_005_-01h00HWstat_HwPros20190324_1704_3Dt" + CURRENT_SUFFIX

# Lines after shi and oev, as in the DDShip exercises (FH writes CRLF, no final newline).
_COMMON_LINES = (
    " ",
    "alg,DDSHIP_scenario1.inv",
    "ini,schelde.coordinate-systems.v30.xml",
    "kan,ECA_TGD_Duplex.inv",
    "ecdis,default",
    "rad,ECATGDDuplex.cnt",
    "{wind}",
    "data,..\\bod\\Duplex_005.sea-floor.v30.xml",
    "{current}",
    "data,..\\tide\\Duplex_005_-01h00HWstat_HwPros20190324_1704_2Dt.tide.v30.xml",
    "**col,ECA_TGD_Duplex_col.inv",
    "pos,DDShip_scenario1.xml",
    "sle,none.inv",
)


def scenario_wind_current(fh_scenario: str) -> Tuple[bool, bool]:
    """
    (wind, current) of a scenario name.

    Raises:
        ValueError: If the name is not in FH_SCENARIOS.
    """

    try:
        return FH_SCENARIOS[fh_scenario]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown FH scenario {fh_scenario!r}; valid: {list(FH_SCENARIOS)}.") from None


def _ship_lines(ship_model: ShipModel) -> Tuple[str, str, str]:
    """
    (name part, shi, oev) of a ship model.

    Raises:
        ValueError: If the ship model has no FH exercise.
    """

    try:
        return _SHIP_LINES[ship_model]
    except KeyError:
        raise ValueError(f"No FH exercise for ShipModel.{getattr(ship_model, 'name', ship_model)}; "
                         f"supported: {[m.name for m in _SHIP_LINES]}.") from None


def exercise_name(ship_model: ShipModel, fh_scenario: str) -> str:
    """
    File stem of the exercise, e.g. DDShip_myzako_37_scenario_windnocurrent.
    """

    scenario_wind_current(fh_scenario)
    return f"DDShip_{_ship_lines(ship_model)[0]}_scenario_{fh_scenario}"


def exercise_text(ship_model: ShipModel, fh_scenario: str) -> str:
    """
    Content of the exercise file for a ship model and scenario.
    """

    wind, current = scenario_wind_current(fh_scenario)
    _, shi, oev = _ship_lines(ship_model)
    lines = [f"shi,{shi}", f"oev,{oev}"]
    for line in _COMMON_LINES:
        lines.append(line.format(wind=_WIND_LINE if wind else COMMENT_PREFIX + _WIND_LINE,
                                 current=_CURRENT_LINE if current else COMMENT_PREFIX + _CURRENT_LINE))
    return "\r\n".join(lines)


def write_exercise(ship_model: ShipModel, fh_scenario: str, folder: Union[str, Path]) -> Path:
    """
    Write the exercise into `folder` (FH's exercise folder), replacing an
    existing file of the same name (left untouched if already identical).

    Returns:
        Path of the written file.

    Raises:
        FileNotFoundError: If `folder` does not exist.
        ValueError: Unknown scenario or ship model without an FH exercise.
    """

    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"FH exercise folder not found: '{folder}'. Check SIMEXE_REPO_FOLDER.")
    path = folder / f"{exercise_name(ship_model, fh_scenario)}.tab"
    content = exercise_text(ship_model, fh_scenario).encode("ascii")
    if path.is_file() and path.read_bytes() == content:
        return path
    # Written next to the target and swapped in, so FH never reads a half-written file.
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(content)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def exercise_wind_current(path: Union[str, Path]) -> Tuple[bool, bool]:
    """
    (wind, current) of an existing exercise file: whether it has an active
    (not commented out) wind and current data line.
    """

    wind = current = False
    for raw in Path(path).read_text(encoding="latin-1").splitlines():
        line = raw.strip()
        if line.startswith(COMMENT_PREFIX) or not line.lower().startswith("data,"):
            continue
        name = line.lower()
        wind = wind or name.endswith(WIND_SUFFIX)
        current = current or name.endswith(CURRENT_SUFFIX)
    return wind, current
