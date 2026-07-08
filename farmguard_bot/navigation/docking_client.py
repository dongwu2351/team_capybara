"""Docking client placeholder."""


class DockingClient:
    """Simple docking state holder."""

    def __init__(self):
        self.is_docked = False

    def dock(self):
        self.is_docked = True

    def undock(self):
        self.is_docked = False

