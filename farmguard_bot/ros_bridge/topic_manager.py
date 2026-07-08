"""Topic name helper."""


class TopicManager:
    """Build namespaced topic names for each robot."""

    def __init__(self, robot_id="robot1"):
        self.robot_id = robot_id

    def topic(self, name):
        return f"/{self.robot_id}/{name.strip('/')}"

