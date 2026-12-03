"""Tests for visualization module — no GPU required."""
import numpy as np
import os
import tempfile
import pytest
from src.visualization import load_velodyne, load_calib, project_lidar_to_image


class TestLoadVelodyne:
    def test_shape(self):
        """Velodyne loader should return Nx3 array."""
        dummy = np.random.rand(200, 4).astype(np.float32)
        path = os.path.join(tempfile.gettempdir(), "test_velo.bin")
        dummy.tofile(path)

        result = load_velodyne(path)
        assert result.shape == (200, 3)
        os.remove(path)

    def test_drops_reflectance(self):
        """Should drop the 4th column (reflectance)."""
        dummy = np.array([[1, 2, 3, 0.5], [4, 5, 6, 0.9]], dtype=np.float32)
        path = os.path.join(tempfile.gettempdir(), "test_velo2.bin")
        dummy.tofile(path)

        result = load_velodyne(path)
        assert result.shape[1] == 3
        np.testing.assert_array_almost_equal(result[0], [1, 2, 3])
        os.remove(path)


class TestLoadCalib:
    def _create_dummy_calib(self):
        path = os.path.join(tempfile.gettempdir(), "test_calib.txt")
        with open(path, 'w') as f:
            f.write("P0: " + " ".join(["0.0"] * 12) + "\n")
            f.write("P1: " + " ".join(["0.0"] * 12) + "\n")
            f.write("P2: " + " ".join(["1.0"] * 12) + "\n")
            f.write("P3: " + " ".join(["0.0"] * 12) + "\n")
            f.write("R0_rect: " + " ".join(["1.0"] * 9) + "\n")
            f.write("Tr_velo_to_cam: " + " ".join(["1.0"] * 12) + "\n")
            f.write("Tr_imu_to_velo: " + " ".join(["0.0"] * 12) + "\n")
        return path

    def test_shapes(self):
        path = self._create_dummy_calib()
        P2, R0, Tr = load_calib(path)
        assert P2.shape == (3, 4)
        assert R0.shape == (4, 4)
        assert Tr.shape == (4, 4)
        os.remove(path)

    def test_r0_is_4x4(self):
        """R0_rect should be embedded in 4x4 identity."""
        path = self._create_dummy_calib()
        _, R0, _ = load_calib(path)
        assert R0[3, 3] == 1.0
        os.remove(path)


class TestProjection:
    def test_filters_behind_camera(self):
        """Points behind camera (negative depth) should be removed."""
        points = np.array([[0, 0, 5], [0, 0, -5]], dtype=np.float64)
        P2 = np.eye(3, 4)
        R0 = np.eye(4)
        Tr = np.eye(4)
        u, v, d = project_lidar_to_image(points, P2, R0, Tr, 100, 100)
        assert len(d) == 1
        assert d[0] == 5.0

class TestDepthOverlay:
    def test_zone_colours(self):
        from src.visualization import DEPTH_ZONES, zone_colours
        cols = zone_colours([5.0, 15.0, 40.0, 50.0])
        assert tuple(cols[0]) == DEPTH_ZONES[0][3]   # blue, 0-10 m
        assert tuple(cols[1]) == DEPTH_ZONES[1][3]   # green, 10-25 m
        assert tuple(cols[2]) == DEPTH_ZONES[2][3]   # red, 25-50 m
        assert tuple(cols[3]) == DEPTH_ZONES[2][3]   # 50 m is still red

    def test_points_beyond_50m_are_dropped(self):
        from src.visualization import lidar_range_points
        # identity "calibration": camera looks along +z of the point coordinates
        P2 = np.hstack([np.eye(3), np.zeros((3, 1))])
        points = np.array([[0.0, 0.0, 30.0], [0.0, 0.0, 60.0], [0.0, 0.0, -5.0]])
        u, v, rng = lidar_range_points(points, P2, np.eye(4), np.eye(4), 10, 10)
        assert list(rng) == [30.0]

    def test_range_is_euclidean(self):
        from src.visualization import lidar_range_points
        P2 = np.hstack([np.eye(3), np.zeros((3, 1))])
        u, v, rng = lidar_range_points(np.array([[3.0, 0.0, 4.0]]), P2, np.eye(4), np.eye(4), 10, 10)
        assert rng[0] == pytest.approx(5.0)

    def test_overlay_keeps_image_size(self):
        from PIL import Image
        from src.visualization import create_lidar_overlay
        tmp = tempfile.mkdtemp()
        img_path = os.path.join(tmp, "img.png")
        Image.new("RGB", (64, 32), (128, 128, 128)).save(img_path)
        velo_path = os.path.join(tmp, "velo.bin")
        np.array([[1, 1, 8, 0], [0, 0, 20, 0], [2, 1, 30, 0]], dtype=np.float32).tofile(velo_path)
        calib_path = os.path.join(tmp, "calib.txt")
        with open(calib_path, "w") as f:
            f.write("P2: 1 0 32 0 0 1 16 0 0 0 1 0\n")
            f.write("R0_rect: 1 0 0 0 1 0 0 0 1\n")
            f.write("Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")
        out = create_lidar_overlay(img_path, velo_path, calib_path, save_path=os.path.join(tmp, "o.png"))
        assert out.size == (64, 32)
        arr = np.array(out)
        assert (arr != 128).any()  # some points were drawn
        assert os.path.exists(os.path.join(tmp, "o.png"))


class TestBev:
    def test_forward_points_land_in_front_of_ego(self):
        from src.visualization import create_bev
        path = os.path.join(tempfile.gettempdir(), "test_bev.bin")
        np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32).tofile(path)   # 10 m straight ahead
        bev = create_bev(path)
        rows, cols = np.nonzero(bev)
        assert len(rows) == 1
        assert cols[0] == bev.shape[1] // 2                   # centred laterally
        assert rows[0] == bev.shape[0] - 1 - 100              # 10 m / 0.1 m above the bottom row
        os.remove(path)
