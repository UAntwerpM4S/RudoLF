"""
FH entry points: every full-scale preset is supported (the Tripoli drafts as
azipod ships), the model-scale B01 is refused.
"""

import pytest

from types import SimpleNamespace
from fw.dynamics.fh_tabular_model import FhTabularModel, fh_rudder_sign
from fw.ships.ship_factory import (FH_UNSUPPORTED_SHIP_MODELS, MODEL_SCALE_SHIP_MODELS, TRIPOLI_HULL_SHIP_MODELS,
                                   ShipModel, create_ship, require_fh_supported)


class _FakeEngine:
    """
    Minimal stand-in for an FH engine: ship_model and the wind/current attributes.
    """

    def __init__(self, ship_model):
        """
        Store the ship model; no wind or current.
        """

        self.ship_model = ship_model
        self.simulates_wind = self.simulates_current = self.random_wind = False


@pytest.mark.parametrize("ship_model", sorted(MODEL_SCALE_SHIP_MODELS, key=lambda m: m.name))
def test_model_scale_models_rejected_for_fh(ship_model):
    """
    Model-scale presets (B01) have no FH ship model: refused at construction.
    """

    with pytest.raises(ValueError, match="model-scale"):
        require_fh_supported(ship_model, "test")
    with pytest.raises(ValueError, match="FhTabularModel"):
        FhTabularModel(create_ship(ship_model).specifications, _FakeEngine(ship_model))


@pytest.mark.parametrize("ship_model", [m for m in ShipModel if m not in FH_UNSUPPORTED_SHIP_MODELS])
def test_full_scale_models_accepted_for_fh(ship_model):
    """
    All full-scale presets, TRIPOLI_38/45 included, pass the guard.
    """

    require_fh_supported(ship_model, "test")
    FhTabularModel(create_ship(ship_model).specifications, _FakeEngine(ship_model))


@pytest.mark.parametrize("ship_model", sorted(TRIPOLI_HULL_SHIP_MODELS, key=lambda m: m.name))
def test_tripoli_drafts_steer_with_azipods(ship_model):
    """
    Every Tripoli draft takes the azipod branch with TRIPOLI's rudder sign (+1).
    """

    assert fh_rudder_sign(ship_model) == fh_rudder_sign(ShipModel.TRIPOLI) == 1.0
    calls = []
    azipod = SimpleNamespace(setDesiredDirection=lambda deg: calls.append(("dir", deg)),
                             setEngineLeverValue=lambda v: calls.append(("lever", v)))
    ship = SimpleNamespace(getAzipodControls=lambda: [azipod],
                           getRudderControls=lambda: pytest.fail("rudder branch for a Tripoli draft"),
                           getShipVelocityOverGround=lambda: SimpleNamespace(x=1.0, y=0.0),
                           getShipYawRate=lambda: 0.0)
    engine = SimpleNamespace(ship_model=ship_model, ship_interface=ship,
                             math_model=SimpleNamespace(simulateSeconds=lambda dt: None),
                             simulates_wind=False, simulates_current=False, random_wind=False)
    model = FhTabularModel(create_ship(ship_model).specifications, engine)
    model.step(None, 0.1, 0.5, 0.1)
    assert calls[0][0] == "dir" and calls[0][1] == pytest.approx(5.729578, rel=1e-5)
    assert calls[1] == ("lever", 0.5)
