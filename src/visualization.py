"""
LiDAR projection, depth overlay, BEV generation, and result visualization.

The depth overlay follows Chapter 8 of the thesis (Section 8.3.2): points in front of the
camera are projected with P2 * R0_rect * Tr_velo_to_cam, their range from the LiDAR is
d = sqrt(x^2 + y^2 + z^2), and each point is drawn in one of three colours, the same three
that the prompts describe: blue for 0-10 m, green for 10-25 m, red for 25-50 m. Points
beyond 50 m are discarded.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ─── Depth zones (must match the colour bands in scene_analyzer.SYSTEM_PREAMBLE) ───

MAX_RANGE_M = 50.0
DEPTH_ZONES = [
    # (lower bound m, upper bound m, name, RGB colour)
    (0.0, 10.0, "near 0-10 m", (0, 80, 255)),
    (10.0, 25.0, "mid 10-25 m", (0, 200, 0)),
    (25.0, MAX_RANGE_M, "far 25-50 m", (255, 0, 0)),
]


# ─── LiDAR utilities ─────────────────────────────────────


def load_velodyne(bin_path):
    """Load Velodyne point cloud from .bin file. Returns Nx3 (x, y, z) in the LiDAR frame."""
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return points[:, :3]


def load_calib(calib_path):
    """Parse KITTI calibration file. Returns P2 (3x4), R0_rect (4x4), Tr_velo_to_cam (4x4)."""
    calib = {}
    with open(calib_path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, *vals = line.strip().split()
            key = key.rstrip(":")
            calib[key] = np.array([float(v) for v in vals])

    P2 = calib["P2"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = calib["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :4] = calib["Tr_velo_to_cam"].reshape(3, 4)
    return P2, R0, Tr


def project_lidar_to_image(points_3d, P2, R0, Tr, img_w, img_h):
    """
    Project 3D LiDAR points onto the image plane.

    Keeps points in front of the camera (positive depth after projection) that land inside
    the image. Returns pixel columns u, rows v and the camera-frame depth of each kept point.
    """
    n = points_3d.shape[0]
    pts_hom = np.hstack([points_3d, np.ones((n, 1))])
    pts_cam = (P2 @ R0 @ Tr @ pts_hom.T).T

    depth = pts_cam[:, 2]
    mask = depth > 0
    safe = np.where(mask, depth, 1.0)

    u = (pts_cam[:, 0] / safe).astype(int)
    v = (pts_cam[:, 1] / safe).astype(int)
    mask &= (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)

    return u[mask], v[mask], depth[mask]


def lidar_range_points(points_3d, P2, R0, Tr, img_w, img_h, max_range=MAX_RANGE_M):
    """
    Points for the depth overlay: in front of the camera, inside the image, and within
    max_range of the LiDAR. Returns u, v and the range d = sqrt(x^2 + y^2 + z^2) in metres.
    """
    n = points_3d.shape[0]
    pts_hom = np.hstack([points_3d, np.ones((n, 1))])
    pts_cam = (P2 @ R0 @ Tr @ pts_hom.T).T
    depth = pts_cam[:, 2]
    rng = np.linalg.norm(points_3d, axis=1)

    mask = (depth > 0) & (rng <= max_range)
    safe = np.where(depth > 0, depth, 1.0)
    u = (pts_cam[:, 0] / safe).astype(int)
    v = (pts_cam[:, 1] / safe).astype(int)
    mask &= (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    return u[mask], v[mask], rng[mask]


def zone_colours(ranges):
    """RGB colour (uint8, Nx3) of each point by depth zone. Points beyond 50 m get no zone."""
    ranges = np.asarray(ranges, dtype=float)
    colours = np.zeros((len(ranges), 3), dtype=np.uint8)
    for lo, hi, _, rgb in DEPTH_ZONES:
        sel = (ranges >= lo) & (ranges < hi) if hi < MAX_RANGE_M else (ranges >= lo) & (ranges <= hi)
        colours[sel] = rgb
    return colours


# ─── Visualization functions ─────────────────────────────


def draw_depth_overlay(img_arr, u, v, ranges, radius=1):
    """Draw the zone-coloured points onto a copy of an RGB image array (HxWx3)."""
    out = img_arr.copy()
    h, w = out.shape[:2]
    colours = zone_colours(ranges)
    # Far points first, so near points stay visible where they overlap
    order = np.argsort(-np.asarray(ranges))
    r = max(int(radius), 1)
    for dy in range(-(r - 1), r):
        for dx in range(-(r - 1), r):
            uu = np.clip(u[order] + dx, 0, w - 1)
            vv = np.clip(v[order] + dy, 0, h - 1)
            out[vv, uu] = colours[order]
    return out


def create_lidar_overlay(image_path, velodyne_path, calib_path, save_path=None, radius=2):
    """
    Image with the LiDAR points drawn on it in the three depth-zone colours.

    The overlay is drawn at the camera's native resolution, with no title, axes or colour bar,
    so the model sees only the scene and the coloured points. Returns a PIL image.
    """
    img = np.array(Image.open(image_path).convert("RGB"))
    h, w = img.shape[:2]
    points = load_velodyne(velodyne_path)
    P2, R0, Tr = load_calib(calib_path)
    u, v, rng = lidar_range_points(points, P2, R0, Tr, w, h)
    overlay = Image.fromarray(draw_depth_overlay(img, u, v, rng, radius=radius))

    if save_path:
        folder = os.path.dirname(save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        overlay.save(save_path)
    return overlay


def zone_legend_handles():
    """Legend entries for figures that show the overlay."""
    from matplotlib.patches import Patch

    return [Patch(color=np.array(rgb) / 255.0, label=name) for _, _, name, rgb in DEPTH_ZONES]


def create_bev(velodyne_path, lateral_range=(-20, 20), forward_range=(0, 40), res=0.1):
    """
    Bird's Eye View occupancy image from a LiDAR point cloud.

    KITTI's Velodyne frame has x forward, y to the left and z up. The image has the lateral
    axis (right positive) horizontally and the forward axis vertically, ego vehicle at the
    bottom centre. Returns a 2D numpy array.
    """
    points = load_velodyne(velodyne_path)
    lateral = -points[:, 1]
    forward = points[:, 0]
    mask = ((lateral > lateral_range[0]) & (lateral < lateral_range[1])
            & (forward > forward_range[0]) & (forward < forward_range[1]))

    bev_h = int((forward_range[1] - forward_range[0]) / res)
    bev_w = int((lateral_range[1] - lateral_range[0]) / res)
    bev = np.zeros((bev_h, bev_w), dtype=np.float32)

    col = ((lateral[mask] - lateral_range[0]) / res).astype(int)
    row = bev_h - 1 - ((forward[mask] - forward_range[0]) / res).astype(int)
    valid = (col >= 0) & (col < bev_w) & (row >= 0) & (row < bev_h)
    bev[row[valid], col[valid]] = 1.0
    return bev


def create_combined_view(image_path, velodyne_path, calib_path, save_path=None, show=True):
    """Side-by-side figure: RGB, RGB with depth overlay, and BEV."""
    img = np.array(Image.open(image_path).convert("RGB"))
    overlay = np.array(create_lidar_overlay(image_path, velodyne_path, calib_path))
    bev = create_bev(velodyne_path)

    fig, axes = plt.subplots(1, 3, figsize=(22, 5), gridspec_kw={"width_ratios": [3, 3, 1.3]})
    axes[0].imshow(img)
    axes[0].set_title("Front camera (RGB)")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("RGB + LiDAR depth (as given to the model)")
    axes[1].axis("off")
    axes[1].legend(handles=zone_legend_handles(), loc="lower right", fontsize=8, framealpha=0.8)

    axes[2].imshow(bev, cmap="gray_r", extent=[-20, 20, 0, 40])
    axes[2].set_title("Bird's Eye View (LiDAR)")
    axes[2].set_xlabel("Lateral (m, right positive)")
    axes[2].set_ylabel("Forward (m)")

    plt.tight_layout()
    if save_path:
        folder = os.path.dirname(save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    if save_path:
        return Image.open(save_path)
    return None


def display_results(image, analysis_text, title="VLM Scene Analysis", save_path=None, show=True):
    """Display input image alongside VLM analysis text."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [1, 1]})

    ax1.imshow(image)
    ax1.set_title("Input Scene", fontsize=13)
    ax1.axis("off")

    ax2.text(0.05, 0.95, analysis_text, transform=ax2.transAxes, fontsize=9, verticalalignment="top",
             fontfamily="monospace", wrap=True,
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax2.set_title("VLM Analysis", fontsize=13)
    ax2.axis("off")

    plt.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout()

    if save_path:
        folder = os.path.dirname(save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close(fig)
