"""Depth estimation helpers for object detections."""


class DepthEstimator:
    """Read depth at the center of a bounding box."""

    def depth_at_bbox_center(self, depth_image, bbox):
        if depth_image is None or bbox is None:
            return None

        x1, y1, x2, y2 = bbox
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return depth_image[center_y][center_x]

