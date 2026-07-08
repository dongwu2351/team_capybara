"""Small wrapper placeholder for Nav2 goal control."""


class Nav2Client:
    """Track navigation goals until the real Nav2 action client is added."""

    def __init__(self):
        self.current_goal = None

    def send_goal(self, pose):
        self.current_goal = pose
        return pose

    def cancel_goal(self):
        self.current_goal = None

