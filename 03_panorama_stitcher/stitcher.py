"""Core panorama stitching pipeline: SIFT/ORB, RANSAC, MST auto-order, and multi-band blending."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class StitchConfig:
    """Configuration for multi-image panorama stitching."""

    feature: str = "sift"  # "sift" or "orb"
    blend: str = "multiband"  # "multiband" or "feather"
    ratio_thresh: float = 0.75
    ransac_thresh: float = 4.0
    min_inliers: int = 18
    auto_order: bool = True
    max_input_width: int = 1000
    pyramid_levels: int = 5
    max_canvas_dim: int = 5000


@dataclass
class PairMatch:
    """Verified pairwise homography and RANSAC inliers between two frames."""

    src_idx: int
    dst_idx: int
    H_src_to_dst: np.ndarray
    num_inliers: int
    inlier_matches: list[cv2.DMatch]


@dataclass
class StitchResult:
    """Final panorama output and stitching diagnostics."""

    set_name: str
    input_paths: list[Path]
    ordered_indices: list[int]
    anchor_idx: int
    feature_method: str
    blend_method: str
    auto_order: bool
    avg_inliers: float
    output_size: tuple[int, int]  # (width, height)
    panorama_bgr: np.ndarray
    frames_bgr: list[np.ndarray]
    keypoints: list[tuple[cv2.KeyPoint, ...]]
    anchor_match: Optional[PairMatch] = None
    pair_inliers: list[dict] = field(default_factory=list)

    @property
    def ordered_names(self) -> list[str]:
        return [self.input_paths[i].name for i in self.ordered_indices]

    def to_dict(self) -> dict:
        """Convert stitch summary into a JSON-serializable dictionary."""
        return {
            "set_name": self.set_name,
            "frames_input": len(self.input_paths),
            "frames_stitched": len(self.ordered_indices),
            "feature": self.feature_method,
            "blend": self.blend_method,
            "auto_order": self.auto_order,
            "ordered_files": self.ordered_names,
            "anchor_file": self.input_paths[self.anchor_idx].name,
            "avg_inliers": round(float(self.avg_inliers), 1),
            "output_width": int(self.output_size[0]),
            "output_height": int(self.output_size[1]),
            "pairs": self.pair_inliers,
        }


def load_image_set(
    folder: Path | str, max_width: int = 1000
) -> tuple[list[Path], list[np.ndarray]]:
    """Load and resize images from a panorama folder."""
    fdir = Path(folder)
    if not fdir.is_dir():
        raise FileNotFoundError(f"Panorama directory not found: {fdir}")

    paths = sorted(
        p
        for p in fdir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(paths) < 2:
        raise ValueError(f"Panorama folder {fdir.name} needs at least 2 images, found {len(paths)}.")

    frames: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(
                img,
                (max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        frames.append(img)
    return paths, frames


def extract_features(
    frames_bgr: list[np.ndarray], method: str = "sift"
) -> tuple[list[tuple[cv2.KeyPoint, ...]], list[np.ndarray]]:
    """Extract keypoints and descriptors for every frame."""
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=2500)
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=3000)
    else:
        raise ValueError(f"Unsupported feature extractor: {method}")

    kps_all: list[tuple[cv2.KeyPoint, ...]] = []
    des_all: list[np.ndarray] = []
    for img in frames_bgr:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, des = detector.detectAndCompute(gray, None)
        kps_all.append(kps or ())
        des_all.append(des if des is not None else np.empty((0, 1)))
    return kps_all, des_all


def match_pair(
    src_idx: int,
    dst_idx: int,
    kps_all: list[tuple[cv2.KeyPoint, ...]],
    des_all: list[np.ndarray],
    feature_method: str = "sift",
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 4.0,
    min_inliers: int = 18,
) -> Optional[PairMatch]:
    """Match descriptors with Lowe's ratio test and verify a planar RANSAC homography."""
    des_src = des_all[src_idx]
    des_dst = des_all[dst_idx]
    if len(des_src) < 8 or len(des_dst) < 8:
        return None

    norm = cv2.NORM_L2 if feature_method == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm)
    raw_matches = matcher.knnMatch(des_src, des_dst, k=2)

    good: list[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < min_inliers:
        return None

    pts_src = np.float32([kps_all[src_idx][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_dst = np.float32([kps_all[dst_idx][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None or abs(float(H[2, 2])) < 1e-6:
        return None

    H = H / H[2, 2]
    det = abs(float(np.linalg.det(H[:2, :2])))
    if det < 0.15 or det > 6.5:
        return None

    inlier_mask = mask.ravel().astype(bool)
    inlier_matches = [m for m, ok in zip(good, inlier_mask) if ok]
    if len(inlier_matches) < min_inliers:
        return None

    inlier_matches.sort(key=lambda m: m.distance)
    return PairMatch(
        src_idx=src_idx,
        dst_idx=dst_idx,
        H_src_to_dst=H.astype(np.float64),
        num_inliers=len(inlier_matches),
        inlier_matches=inlier_matches,
    )


def _longest_tree_order(adj: dict[int, list[int]], start_node: int) -> list[int]:
    """Extract an end-to-end linear ordering along the MST's diameter."""
    def bfs_farthest(root: int) -> tuple[int, dict[int, int]]:
        dist = {root: 0}
        parent = {root: -1}
        q = deque([root])
        farthest = root
        while q:
            u = q.popleft()
            if dist[u] > dist[farthest]:
                farthest = u
            for v in adj.get(u, []):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
        return farthest, parent

    end_a, _ = bfs_farthest(start_node)
    end_b, parent_b = bfs_farthest(end_a)

    diameter: list[int] = []
    cur = end_b
    while cur != -1:
        diameter.append(cur)
        cur = parent_b[cur]
    diameter.reverse()

    # Include any side-branch nodes right after their attachment point
    seen = set(diameter)
    full_order = list(diameter)
    q = deque(diameter)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                full_order.append(v)
                q.append(v)
    return full_order


def _orient_left_to_right(
    order: list[int],
    frames_bgr: list[np.ndarray],
    edge_lookup: dict[tuple[int, int], PairMatch],
) -> list[int]:
    """Ensure order[1] maps to the right of order[0] (tx > 0)."""
    if len(order) < 2:
        return order
    a, b = order[0], order[1]
    pm = edge_lookup.get((a, b)) or edge_lookup.get((b, a))
    if pm is None:
        return order

    H_b_to_a = pm.H_src_to_dst if pm.src_idx == b else np.linalg.inv(pm.H_src_to_dst)
    hb, wb = frames_bgr[b].shape[:2]
    ha, wa = frames_bgr[a].shape[:2]
    center_b = np.array([[[wb * 0.5, hb * 0.5]]], dtype=np.float64)
    mapped = cv2.perspectiveTransform(center_b, H_b_to_a)[0, 0]
    if mapped[0] < (wa * 0.5):
        return list(reversed(order))
    return order


def build_mst_and_order(
    n_frames: int,
    frames_bgr: list[np.ndarray],
    kps_all: list[tuple[cv2.KeyPoint, ...]],
    des_all: list[np.ndarray],
    config: StitchConfig,
) -> tuple[list[int], dict[int, list[int]], dict[tuple[int, int], PairMatch]]:
    """Compute pairwise matches, build MST, and extract left-to-right frame order."""
    candidates: list[PairMatch] = []
    if config.auto_order:
        for i in range(n_frames):
            for j in range(i + 1, n_frames):
                pm = match_pair(
                    i,
                    j,
                    kps_all,
                    des_all,
                    feature_method=config.feature,
                    ratio_thresh=config.ratio_thresh,
                    ransac_thresh=config.ransac_thresh,
                    min_inliers=config.min_inliers,
                )
                if pm is not None:
                    candidates.append(pm)
    else:
        for i in range(n_frames - 1):
            pm = match_pair(
                i,
                i + 1,
                kps_all,
                des_all,
                feature_method=config.feature,
                ratio_thresh=config.ratio_thresh,
                ransac_thresh=config.ransac_thresh,
                min_inliers=config.min_inliers,
            )
            if pm is not None:
                candidates.append(pm)

    if not candidates:
        raise ValueError("No valid overlapping image pairs found; try lowering --ratio or checking overlap.")

    # Kruskal Maximum Spanning Tree sorted by descending RANSAC inliers
    candidates.sort(key=lambda m: m.num_inliers, reverse=True)
    parent = list(range(n_frames))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj: dict[int, list[int]] = {i: [] for i in range(n_frames)}
    edge_lookup: dict[tuple[int, int], PairMatch] = {}

    for pm in candidates:
        ra, rb = find(pm.src_idx), find(pm.dst_idx)
        if ra != rb:
            parent[ra] = rb
            adj[pm.src_idx].append(pm.dst_idx)
            adj[pm.dst_idx].append(pm.src_idx)
            edge_lookup[(pm.src_idx, pm.dst_idx)] = pm
            edge_lookup[(pm.dst_idx, pm.src_idx)] = pm

    # Pick largest connected component
    visited = set()
    best_comp: list[int] = []
    for i in range(n_frames):
        if i in visited or not adj[i]:
            continue
        comp = []
        q = deque([i])
        visited.add(i)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    if len(best_comp) < 2:
        raise ValueError("Could not connect at least 2 images with sufficient RANSAC inliers.")

    if config.auto_order:
        order = _longest_tree_order(adj, best_comp[0])
        order = _orient_left_to_right(order, frames_bgr, edge_lookup)
    else:
        order = sorted(best_comp)

    return order, adj, edge_lookup


def chain_global_homographies(
    order: list[int],
    adj: dict[int, list[int]],
    edge_lookup: dict[tuple[int, int], PairMatch],
) -> tuple[int, dict[int, np.ndarray]]:
    """Anchor center frame to identity and propagate homographies outward along MST."""
    anchor_idx = order[len(order) // 2]
    H_global: dict[int, np.ndarray] = {anchor_idx: np.eye(3, dtype=np.float64)}

    q = deque([anchor_idx])
    while q:
        parent = q.popleft()
        for child in adj.get(parent, []):
            if child in H_global or child not in order:
                continue
            pm = edge_lookup[(child, parent)]
            H_child_to_parent = (
                pm.H_src_to_dst
                if pm.src_idx == child
                else np.linalg.inv(pm.H_src_to_dst)
            )
            H_c = H_global[parent] @ H_child_to_parent
            if abs(float(H_c[2, 2])) > 1e-6:
                H_c = H_c / H_c[2, 2]
            H_global[child] = H_c
            q.append(child)

    return anchor_idx, H_global


def warp_frames_to_canvas(
    order: list[int],
    frames_bgr: list[np.ndarray],
    H_global: dict[int, np.ndarray],
    max_canvas_dim: int = 5000,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Inverse-warp all ordered frames and binary validity masks onto a shared canvas."""
    all_corners = []
    for idx in order:
        h, w = frames_bgr[idx].shape[:2]
        pts = np.array(
            [[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], dtype=np.float64
        )
        warped_pts = cv2.perspectiveTransform(pts, H_global[idx]).reshape(-1, 2)
        all_corners.append(warped_pts)

    stacked = np.vstack(all_corners)
    x_min, y_min = np.floor(stacked.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(stacked.max(axis=0)).astype(int)
    cw = max(1, int(x_max - x_min))
    ch = max(1, int(y_max - y_min))

    scale = 1.0
    if max(cw, ch) > max_canvas_dim:
        scale = max_canvas_dim / float(max(cw, ch))
        cw = max(1, int(round(cw * scale)))
        ch = max(1, int(round(ch * scale)))

    S = np.diag([scale, scale, 1.0])
    T = np.array(
        [[1.0, 0.0, -float(x_min) * scale], [0.0, 1.0, -float(y_min) * scale], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    warped_imgs: list[np.ndarray] = []
    warped_masks: list[np.ndarray] = []

    for idx in order:
        img = frames_bgr[idx]
        h, w = img.shape[:2]
        M = T @ S @ H_global[idx]
        w_img = cv2.warpPerspective(img, M, (cw, ch), flags=cv2.INTER_LINEAR)
        src_mask = np.full((h, w), 255, dtype=np.uint8)
        w_mask = cv2.warpPerspective(src_mask, M, (cw, ch), flags=cv2.INTER_NEAREST)
        w_mask = cv2.erode(w_mask, erode_k, iterations=1)
        w_img[w_mask == 0] = 0
        warped_imgs.append(w_img)
        warped_masks.append(w_mask)

    return warped_imgs, warped_masks


def blend_feather(
    warped_imgs: list[np.ndarray], warped_masks: list[np.ndarray]
) -> np.ndarray:
    """Distance-transform feather blend across all warped frames."""
    ch, cw = warped_masks[0].shape[:2]
    num = np.zeros((ch, cw, 3), dtype=np.float32)
    den = np.zeros((ch, cw, 1), dtype=np.float32)

    for img, mask in zip(warped_imgs, warped_masks):
        valid = (mask > 0).astype(np.uint8)
        if not np.any(valid):
            continue
        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5).astype(np.float32)
        w = np.where(valid > 0, np.power(dist + 1e-2, 1.5), 0.0)[:, :, None]
        num += img.astype(np.float32) * w
        den += w

    blended = num / np.maximum(den, 1e-6)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def blend_multiband(
    warped_imgs: list[np.ndarray],
    warped_masks: list[np.ndarray],
    pyramid_levels: int = 5,
) -> np.ndarray:
    """Multi-band Laplacian pyramid blend over Voronoi distance-transform seams."""
    ch, cw = warped_masks[0].shape[:2]
    base_comp = blend_feather(warped_imgs, warped_masks).astype(np.float32)

    # Distance-to-boundary map per image for Voronoi seam ownership
    dists = []
    union_valid = np.zeros((ch, cw), dtype=bool)
    for mask in warped_masks:
        valid = (mask > 0).astype(np.uint8)
        union_valid |= valid > 0
        d = cv2.distanceTransform(valid, cv2.DIST_L2, 5).astype(np.float32)
        d[valid == 0] = -1.0
        dists.append(d)

    dist_stack = np.stack(dists, axis=0)
    owner = np.argmax(dist_stack, axis=0)

    levels = max(2, min(pyramid_levels, int(np.floor(np.log2(max(min(ch, cw), 16)))) - 1))
    mult = 1 << levels
    pad_h = (mult - (ch % mult)) % mult
    pad_w = (mult - (cw % mult)) % mult

    def pad_arr(arr: np.ndarray) -> np.ndarray:
        if pad_h == 0 and pad_w == 0:
            return arr
        return cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    # Build Laplacian pyramid for each feather-filled warped image and Gaussian pyramid for each seam mask
    lp_blended: list[np.ndarray] = [
        np.zeros((pad_arr(base_comp).shape[0] >> l, pad_arr(base_comp).shape[1] >> l, 3), dtype=np.float32)
        for l in range(levels + 1)
    ]
    weight_sums: list[np.ndarray] = [
        np.zeros((pad_arr(base_comp).shape[0] >> l, pad_arr(base_comp).shape[1] >> l, 1), dtype=np.float32)
        for l in range(levels + 1)
    ]

    for idx, (img, mask) in enumerate(zip(warped_imgs, warped_masks)):
        filled = np.where(mask[:, :, None] > 0, img.astype(np.float32), base_comp)
        seam = ((owner == idx) & union_valid).astype(np.float32)

        g_img = pad_arr(filled)
        g_mask = pad_arr(seam)

        gp_img = [g_img]
        gp_mask = [g_mask]
        for _ in range(levels):
            g_img = cv2.pyrDown(g_img)
            g_mask = cv2.pyrDown(g_mask)
            gp_img.append(g_img)
            gp_mask.append(g_mask)

        # Blend coarsest base level
        w_top = gp_mask[levels][:, :, None]
        lp_blended[levels] += gp_img[levels] * w_top
        weight_sums[levels] += w_top

        # Blend detail Laplacian levels
        for l in range(levels):
            up = cv2.pyrUp(gp_img[l + 1], dstsize=(gp_img[l].shape[1], gp_img[l].shape[0]))
            lap = gp_img[l] - up
            w_l = gp_mask[l][:, :, None]
            lp_blended[l] += lap * w_l
            weight_sums[l] += w_l

    norm_levels = [
        lp_blended[l] / np.maximum(weight_sums[l], 1e-6) for l in range(levels + 1)
    ]

    cur = norm_levels[levels]
    for l in range(levels - 1, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(norm_levels[l].shape[1], norm_levels[l].shape[0]))
        cur = up + norm_levels[l]

    out = cur[:ch, :cw]
    out[~union_valid] = 0.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _crop_to_valid_bounds(
    panorama: np.ndarray, warped_masks: list[np.ndarray]
) -> np.ndarray:
    """Trim empty outer black margins around the stitched panorama."""
    union = np.zeros(warped_masks[0].shape[:2], dtype=np.uint8)
    for m in warped_masks:
        union = cv2.bitwise_or(union, m)
    ys, xs = np.where(union > 0)
    if len(ys) == 0 or len(xs) == 0:
        return panorama
    return panorama[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def stitch_directory(
    folder: Path | str, config: Optional[StitchConfig] = None
) -> StitchResult:
    """Run full panorama stitching on a directory of overlapping images."""
    cfg = config or StitchConfig()
    fdir = Path(folder)
    paths, frames = load_image_set(fdir, max_width=cfg.max_input_width)
    kps_all, des_all = extract_features(frames, method=cfg.feature)

    order, adj, edge_lookup = build_mst_and_order(
        len(frames), frames, kps_all, des_all, cfg
    )
    anchor_idx, H_global = chain_global_homographies(order, adj, edge_lookup)
    warped_imgs, warped_masks = warp_frames_to_canvas(
        order, frames, H_global, max_canvas_dim=cfg.max_canvas_dim
    )

    if cfg.blend == "multiband":
        blended = blend_multiband(warped_imgs, warped_masks, pyramid_levels=cfg.pyramid_levels)
    elif cfg.blend == "feather":
        blended = blend_feather(warped_imgs, warped_masks)
    else:
        raise ValueError(f"Unsupported blend mode: {cfg.blend}")

    cropped = _crop_to_valid_bounds(blended, warped_masks)
    out_h, out_w = cropped.shape[:2]

    # Collect MST edge diagnostics and pick best neighbor match to anchor for debug visualization
    seen_edges = set()
    pair_stats = []
    best_anchor_match: Optional[PairMatch] = None

    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        pm = edge_lookup.get((a, b))
        if pm is not None:
            pair_stats.append(
                {
                    "left": paths[a].name,
                    "right": paths[b].name,
                    "inliers": pm.num_inliers,
                }
            )
            seen_edges.add((min(a, b), max(a, b)))

    for nb in adj.get(anchor_idx, []):
        pm = edge_lookup.get((anchor_idx, nb))
        if pm is not None and (
            best_anchor_match is None or pm.num_inliers > best_anchor_match.num_inliers
        ):
            best_anchor_match = pm

    avg_inliers = (
        float(np.mean([p["inliers"] for p in pair_stats])) if pair_stats else 0.0
    )

    return StitchResult(
        set_name=fdir.name,
        input_paths=paths,
        ordered_indices=order,
        anchor_idx=anchor_idx,
        feature_method=cfg.feature,
        blend_method=cfg.blend,
        auto_order=cfg.auto_order,
        avg_inliers=avg_inliers,
        output_size=(out_w, out_h),
        panorama_bgr=cropped,
        frames_bgr=frames,
        keypoints=kps_all,
        anchor_match=best_anchor_match,
        pair_inliers=pair_stats,
    )


def _letterbox_to_box(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    canvas = np.full((target_h, target_w, 3), (24, 26, 30), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_pipeline_visual(result: StitchResult) -> np.ndarray:
    """Render a 3-row visual: Ordered Inputs, Anchor RANSAC Matches, and Final Panorama."""
    total_w = 1280
    n = len(result.ordered_indices)
    thumb_w = total_w // n
    thumb_h = 180

    thumbs = []
    for pos, idx in enumerate(result.ordered_indices, start=1):
        box = _letterbox_to_box(result.frames_bgr[idx], thumb_w, thumb_h)
        hdr = np.full((28, thumb_w, 3), (20, 22, 26), dtype=np.uint8)
        tag = f"#{pos}: {result.input_paths[idx].name}"
        if idx == result.anchor_idx:
            tag += " [ANCHOR]"
        color = (0, 215, 255) if idx == result.anchor_idx else (230, 234, 238)
        cv2.putText(hdr, tag[:28], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        thumbs.append(np.vstack([hdr, box]))

    row1 = np.hstack(thumbs)
    if row1.shape[1] < total_w:
        pad = np.full((row1.shape[0], total_w - row1.shape[1], 3), (20, 22, 26), dtype=np.uint8)
        row1 = np.hstack([row1, pad])

    # Row 2: RANSAC inlier keypoint match visualization
    if result.anchor_match is not None:
        pm = result.anchor_match
        match_vis = cv2.drawMatches(
            result.frames_bgr[pm.src_idx],
            result.keypoints[pm.src_idx],
            result.frames_bgr[pm.dst_idx],
            result.keypoints[pm.dst_idx],
            pm.inlier_matches[:60],
            None,
            matchColor=(60, 225, 110),
            singlePointColor=(0, 185, 255),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        match_hdr_txt = (
            f"2. RANSAC Inliers ({pm.num_inliers} total, showing top {min(60, pm.num_inliers)}): "
            f"{result.input_paths[pm.src_idx].name} <-> {result.input_paths[pm.dst_idx].name}"
        )
    else:
        match_vis = result.frames_bgr[result.anchor_idx]
        match_hdr_txt = "2. RANSAC Matches"

    row2_box = _letterbox_to_box(match_vis, total_w, 260)
    row2_hdr = np.full((32, total_w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(row2_hdr, match_hdr_txt, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 242, 245), 1, cv2.LINE_AA)
    row2 = np.vstack([row2_hdr, row2_box])

    # Row 3: Final stitched panorama
    pano_h = max(260, min(440, int(round(total_w * (result.output_size[1] / float(max(result.output_size[0], 1)))))))
    row3_box = _letterbox_to_box(result.panorama_bgr, total_w, pano_h)
    row3_hdr = np.full((32, total_w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(
        row3_hdr,
        f"3. Stitched Panorama ({result.blend_method} blend, {result.output_size[0]} x {result.output_size[1]} px)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (80, 225, 130),
        1,
        cv2.LINE_AA,
    )
    row3 = np.vstack([row3_hdr, row3_box])

    banner = np.full((42, total_w, 3), (16, 18, 22), dtype=np.uint8)
    order_str = " -> ".join(result.ordered_names)
    banner_txt = (
        f"{result.set_name}  |  {len(result.ordered_indices)}/{len(result.input_paths)} stitched  |  "
        f"{result.feature_method.upper()} + {result.blend_method}  |  Avg Inliers: {result.avg_inliers:.0f}"
    )
    cv2.putText(banner, banner_txt, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 242, 245), 1, cv2.LINE_AA)

    row1_hdr = np.full((30, total_w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(row1_hdr, f"1. Ordered Inputs ({order_str[:90]})", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 215, 255), 1, cv2.LINE_AA)

    return np.vstack([banner, row1_hdr, row1, row2, row3])
