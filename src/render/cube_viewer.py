"""
starkhand-lab — Cube Viewer Module (Debug Mode)
===============================================
A simple 3D wireframe cube renderer using OpenCV.
Does not require PyOpenGL, making it extremely lightweight and perfect for debugging.
"""

import math

import cv2
import numpy as np


class CubeViewer:
    """
    Renders a 3D wireframe cube onto a 2D OpenCV frame using orthographic projection.
    """

    def __init__(self, size: float = 200.0) -> None:
        self.size = size
        s = size / 2.0
        
        # 8 vertices of a cube centered at origin
        self.nodes = np.array([
            [-s, -s, -s],
            [ s, -s, -s],
            [ s,  s, -s],
            [-s,  s, -s],
            [-s, -s,  s],
            [ s, -s,  s],
            [ s,  s,  s],
            [-s,  s,  s],
        ])

        # 12 edges connecting the vertices
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # Front face
            (4, 5), (5, 6), (6, 7), (7, 4),  # Back face
            (0, 4), (1, 5), (2, 6), (3, 7)   # Connecting edges
        ]

    def _rotate_x(self, theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([
            [1,  0,  0],
            [0,  c, -s],
            [0,  s,  c]
        ])

    def _rotate_y(self, theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([
            [ c, 0, s],
            [ 0, 1, 0],
            [-s, 0, c]
        ])

    def _rotate_z(self, theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

    def draw(
        self,
        frame: np.ndarray,
        center: tuple[int, int],
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float = 0.0,
        color: tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> None:
        """
        Draws the 3D cube on the given frame based on pitch and yaw rotations.

        Parameters
        ----------
        frame : np.ndarray
            The image frame to draw on.
        center : tuple[int, int]
            The (x, y) screen coordinates where the center of the cube should be drawn.
        pitch_deg : float
            Rotation around the X-axis in degrees.
        yaw_deg : float
            Rotation around the Y-axis in degrees.
        roll_deg : float
            Rotation around the Z-axis in degrees.
        color : tuple[int, int, int]
            BGR color of the wireframe.
        thickness : int
            Line thickness.
        """
        pitch = math.radians(pitch_deg)
        yaw = math.radians(yaw_deg)
        roll = math.radians(roll_deg)

        # Apply rotations (Pitch, then Yaw, then Roll)
        rx = self._rotate_x(pitch)
        ry = self._rotate_y(yaw)
        rz = self._rotate_z(roll)
        
        nodes_rotated = self.nodes.dot(rx).dot(ry).dot(rz)
        
        # Simple orthographic projection
        points = []
        for node in nodes_rotated:
            x = int(center[0] + node[0])
            y = int(center[1] + node[1])
            points.append((x, y))

        # Draw the 12 edges
        for p1_idx, p2_idx in self.edges:
            pt1 = points[p1_idx]
            pt2 = points[p2_idx]
            cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)

        # Draw small circles at vertices for a better look
        for pt in points:
            cv2.circle(frame, pt, 3, color, -1, cv2.LINE_AA)
