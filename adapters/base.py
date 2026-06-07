from abc import ABC, abstractmethod
from typing import Any


class SimulatorAdapter(ABC):
    """Common interface for mock, CARLA, and hackathon simulators."""

    @abstractmethod
    def get_frame(self) -> Any:
        """Return the latest camera frame."""
        raise NotImplementedError

    @abstractmethod
    def get_telemetry(self) -> dict[str, Any]:
        """Return simulator telemetry."""
        raise NotImplementedError

    @abstractmethod
    def send_command(self, throttle: float, steering: float, brake: float) -> None:
        """Send joystick-style command to the simulator."""
        raise NotImplementedError

    @abstractmethod
    def get_mission_status(self) -> dict[str, Any]:
        """Return mission status."""
        raise NotImplementedError