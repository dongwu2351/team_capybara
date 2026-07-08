"""Patrol waypoint planner."""


class PatrolPlanner:
    """Return patrol waypoints while keeping the API small for v1."""

    def __init__(self, waypoints=None):
        self.waypoints = list(waypoints or [])
        self._index = 0

    def next_waypoint(self):
        if not self.waypoints:
            return None

        waypoint = self.waypoints[self._index]
        self._index = (self._index + 1) % len(self.waypoints)
        return waypoint

