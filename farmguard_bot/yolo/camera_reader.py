"""Camera frame cache for RGB and depth images."""


class CameraReader:
    """Store the latest RGB and depth frames."""

    def __init__(self):
        self.rgb_frame = None
        self.depth_frame = None

    def update_rgb(self, frame):
        self.rgb_frame = frame

    def update_depth(self, frame):
        self.depth_frame = frame

