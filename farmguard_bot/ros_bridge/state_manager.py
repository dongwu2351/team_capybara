"""Robot state manager."""


class StateManager:
    """Track the high-level system mode."""

    PATROL = "patrol"
    ALERT = "alert"
    APPROACH = "approach"

    def __init__(self):
        self.state = self.PATROL

    def set_alert(self):
        self.state = self.ALERT

    def set_approach(self):
        self.state = self.APPROACH

    def set_patrol(self):
        self.state = self.PATROL

