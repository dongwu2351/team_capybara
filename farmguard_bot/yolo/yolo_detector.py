"""YOLO detector placeholder."""


class YoloDetector:
    """Detector interface to be backed by Ultralytics later."""

    def __init__(self, weights_path=None, confidence_threshold=0.5):
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold

    def detect(self, image):
        if image is None:
            return []
        return []

