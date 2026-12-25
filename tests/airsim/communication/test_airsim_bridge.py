"""
Tests for AirSimBridge simulation speed, rendering toggle and output silencing.
"""

from __future__ import annotations

import sys
import pytest

from pathlib import Path
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parents[3] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from airsim.communication.airsim_bridge import AirSimBridge, _silence_library_output


def test_max_ue5_clock_speed_is_where_the_scaled_epoch_overflows(monkeypatch):
    """
    24 December 2026: 10x still fits in 64 bits, 20x does not (as measured on UE5).
    """

    from airsim.communication import airsim_bridge

    monkeypatch.setattr(airsim_bridge.time, "time_ns", lambda: 1_798_110_000 * 10 ** 9)
    assert 10.0 < airsim_bridge.max_ue5_clock_speed() < 10.3


def test_prepare_model_visualisation_updates_internal_simulation_speed(monkeypatch):
    """
    prepare_model_visualisation sets the client and cached simulation speed and enables rendering.
    """

    bridge = AirSimBridge.__new__(AirSimBridge)
    bridge._connected = True
    bridge._last_health_check = 0.0
    bridge.config = SimpleNamespace(health_check_interval=10)
    bridge._simulation_speed = 1.0
    bridge._rendering_enabled = None
    bridge._controls = None
    bridge.coord_transform = None
    bridge.render_z = 0.0
    client_speed_values = []
    console_commands = []
    bridge._client = SimpleNamespace(
        simGetVehiclePose=lambda: SimpleNamespace(position=SimpleNamespace(z_val=12.5)),
        setCarControls=lambda controls: None,
        simSetSimulationSpeed=lambda value: client_speed_values.append(float(value)),
        simRunConsoleCommand=lambda command: console_commands.append(command) or True,
    )
    bridge._client_speed = None

    bridge._airsim = SimpleNamespace(CarControls=lambda: SimpleNamespace(throttle=0.0, steering=0.0, brake=0.0))

    monkeypatch.setattr(bridge, "load_world_save", lambda save_slot: None)
    monkeypatch.setattr(AirSimBridge, "_ensure_connected", lambda self: True)

    def _fake_load_saved_calibration_reference(client, draw_reference=True, duration=10.0):
        """
        Fake calibration loader: (transform, metadata).
        """

        return object(), {"draw_reference": draw_reference}

    import sys as _sys

    module_name = "fw.common.airsim.tools.calibrate_coords"
    previous_module = _sys.modules.get(module_name)
    _sys.modules[module_name] = SimpleNamespace(
        load_saved_calibration_reference=_fake_load_saved_calibration_reference
    )
    try:
        bridge.prepare_model_visualisation(simulation_speed=20.0)
    finally:
        if previous_module is None:
            del _sys.modules[module_name]
        else:
            _sys.modules[module_name] = previous_module

    assert bridge._simulation_speed == 20.0
    assert client_speed_values == [20.0]
    assert console_commands == ["ShowFlag.Rendering 1"]


def test_set_rendering_enabled_uses_console_command(monkeypatch):
    """
    Rendering is toggled via the UE5 console command.
    """

    bridge = AirSimBridge.__new__(AirSimBridge)
    bridge._connected = True
    bridge._last_health_check = 0.0
    bridge.config = SimpleNamespace(health_check_interval=10)
    bridge._rendering_enabled = None
    issued_commands = []
    bridge._client = SimpleNamespace(
        simRunConsoleCommand=lambda command: issued_commands.append(command) or True,
    )

    monkeypatch.setattr(AirSimBridge, "_ensure_connected", lambda self: True)

    assert bridge.set_rendering_enabled(False) is True
    assert bridge._rendering_enabled is False
    assert issued_commands == ["ShowFlag.Rendering 0"]


def test_silence_library_output_suppresses_stdout_and_stderr(capsys):
    """
    Library output on stdout and stderr is suppressed.
    """

    def _noisy_callback():
        """
        Write to stdout and stderr.
        """

        print("Client Ver:4")
        print("Server Ver:3", file=sys.stderr)
        return "ok"

    result = _silence_library_output(_noisy_callback)
    captured = capsys.readouterr()

    assert result == "ok"
    assert captured.out == ""
    assert captured.err == ""


def test_redraw_keeps_the_origin_drift_measured_at_startup(monkeypatch):
    """
    Redrawing the overlay after an episode must not take the distance sailed for origin drift.
    """

    import json
    from fw.common.airsim.tools import calibrate_coords

    saved = json.loads((calibrate_coords._CONFIG_DIR / "calibration.json").read_text(encoding="utf-8"))
    spawn_x, spawn_y = saved["spawn_position"]
    position = SimpleNamespace(x_val=spawn_x + 3.0, y_val=spawn_y, z_val=0.0)
    bridge = AirSimBridge(SimpleNamespace(use_airsim=False))
    bridge._client = SimpleNamespace(simGetVehiclePose=lambda: SimpleNamespace(position=position),
                                     simSetSimulationSpeed=lambda value: None)
    monkeypatch.setattr(bridge, "load_world_save", lambda save_slot: None)
    monkeypatch.setattr(bridge, "set_rendering_enabled", lambda enabled: True)
    monkeypatch.setattr(AirSimBridge, "_ensure_connected", lambda self: True)
    monkeypatch.setattr(calibrate_coords, "_draw_visualization", lambda *args, **kwargs: None)

    bridge.prepare_model_visualisation(draw_reference=False)
    before = bridge.coord_transform.framework_to_airsim_2d(2245.0, -47.0)
    position.x_val += 1000.0
    bridge.redraw_calibration_reference()
    assert bridge.coord_transform.framework_to_airsim_2d(2245.0, -47.0) == pytest.approx(before)


def test_reconnect_replaces_a_broken_connection(monkeypatch):
    """
    The old connection is closed, also if that fails, and a new client is made.
    """

    from types import SimpleNamespace
    from airsim.communication.airsim_bridge import AirSimBridge
    from airsim.config.airsim_config import AirSimConfig

    def _close() -> None:
        """
        Broken.
        """

        closed.append(True)
        raise OSError("already gone")

    closed, clients = [], []

    def _client(**_kwargs):
        """
        A new CarClient.
        """

        clients.append(SimpleNamespace(confirmConnection=lambda: None, enableApiControl=lambda _on: None,
                                       client=SimpleNamespace(close=_close)))
        return clients[-1]

    bridge = AirSimBridge(AirSimConfig(use_airsim=False, max_retries=0))
    assert not bridge.reconnect()
    bridge._airsim = SimpleNamespace(CarClient=_client, CarControls=lambda: None)
    assert bridge.reconnect() and bridge.reconnect()
    assert len(clients) == 2 and closed == [True]
    assert bridge.is_connected and bridge._client is clients[-1]
