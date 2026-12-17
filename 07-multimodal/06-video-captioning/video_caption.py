"""Synthetic video captioning: connected-component detection, nearest-centroid tracking, motion captions."""

import time
from dataclasses import dataclass, field

BACKGROUND = (20, 20, 20)

NAMED_COLORS = {
    (220, 60, 60): "red",
    (60, 120, 230): "blue",
    (60, 180, 90): "green",
    (240, 200, 60): "yellow",
    (230, 230, 230): "white",
}


@dataclass
class Detection:
    label: str
    color: tuple
    bbox: tuple
    area: int
    centroid: tuple


@dataclass
class Track:
    color: tuple
    label: str
    frames: list = field(default_factory=list)
    detections: list = field(default_factory=list)


@dataclass
class CaptionResult:
    captions: list
    tracks: list
    elapsed: float


def color_name(color):
    return NAMED_COLORS.get(color, "#{:02x}{:02x}{:02x}".format(*color))


def make_frame(width, height, shapes, background=BACKGROUND):
    """Render ('circle', cx, cy, r, color) / ('rect', x, y, w, h, color) shapes into an RGB grid."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    grid = [[background for _ in range(width)] for _ in range(height)]
    for shape in shapes:
        kind = shape[0]
        if kind == "circle":
            _, cx, cy, radius, color = shape
            r2 = radius * radius
            for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
                for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
                    if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                        grid[y][x] = color
        elif kind == "rect":
            _, x, y, w, h, color = shape
            for yy in range(max(0, y), min(height, y + h)):
                for xx in range(max(0, x), min(width, x + w)):
                    grid[yy][xx] = color
        else:
            raise ValueError(f"unknown shape: {kind!r}")
    return grid


def detect_objects(grid, background=BACKGROUND):
    """Find 4-connected same-color components and describe shape/centroid per component."""
    if not grid:
        return []
    height = len(grid)
    width = len(grid[0])
    visited = [[False] * width for _ in range(height)]
    detections = []
    for y in range(height):
        for x in range(width):
            color = grid[y][x]
            if visited[y][x] or color == background:
                continue
            visited[y][x] = True
            stack = [(x, y)]
            area = 0
            sum_x = sum_y = 0
            x0 = x1 = x
            y0 = y1 = y
            while stack:
                cx, cy = stack.pop()
                area += 1
                sum_x += cx
                sum_y += cy
                x0, x1 = min(x0, cx), max(x1, cx)
                y0, y1 = min(y0, cy), max(y1, cy)
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx] and grid[ny][nx] == color:
                        visited[ny][nx] = True
                        stack.append((nx, ny))
            bbox = (x0, y0, x1, y1)
            bbox_area = (x1 - x0 + 1) * (y1 - y0 + 1)
            label = "rect" if area / bbox_area > 0.9 else "circle"
            detections.append(Detection(label, color, bbox, area, (sum_x / area, sum_y / area)))
    return detections


def track_objects(frames, background=BACKGROUND, max_jump=None):
    """Link detections frame-to-frame by nearest centroid among same color/label tracks."""
    tracks = []
    active = []
    for frame_index, grid in enumerate(frames):
        detections = detect_objects(grid, background)
        pairs = []
        for ti, track in enumerate(active):
            last = track.detections[-1]
            for di, det in enumerate(detections):
                if det.label != track.label or det.color != track.color:
                    continue
                dx = det.centroid[0] - last.centroid[0]
                dy = det.centroid[1] - last.centroid[1]
                dist2 = dx * dx + dy * dy
                if max_jump is None or dist2 <= max_jump * max_jump:
                    pairs.append((dist2, ti, di))
        pairs.sort(key=lambda pair: (pair[0], pair[1], pair[2]))
        used_tracks = set()
        used_detections = set()
        next_active = []
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_detections:
                continue
            used_tracks.add(ti)
            used_detections.add(di)
            track = active[ti]
            track.frames.append(frame_index)
            track.detections.append(detections[di])
            next_active.append(track)
        for di, det in enumerate(detections):
            if di not in used_detections:
                track = Track(det.color, det.label, [frame_index], [det])
                tracks.append(track)
                next_active.append(track)
        active = next_active
    return tracks


def _region(cx, cy, width, height):
    horizontal = "left" if cx < width / 3 else "right" if cx >= 2 * width / 3 else "center"
    vertical = "top" if cy < height / 3 else "bottom" if cy >= 2 * height / 3 else ""
    if horizontal == "center":
        return vertical or "center"
    return f"{vertical} {horizontal}".strip()


def _motion(prev, cur, threshold):
    dx = cur.centroid[0] - prev.centroid[0]
    dy = cur.centroid[1] - prev.centroid[1]
    if abs(dx) <= threshold and abs(dy) <= threshold:
        return "stays still"
    if abs(dx) >= abs(dy):
        return "moves right" if dx > 0 else "moves left"
    return "moves down" if dy > 0 else "moves up"


def _exit_side(det, width, height):
    x0, y0, x1, y1 = det.bbox
    if x0 <= 1:
        return "left"
    if x1 >= width - 2:
        return "right"
    if y0 <= 1:
        return "top"
    if y1 >= height - 2:
        return "bottom"
    cx, cy = det.centroid
    if abs(cx - width / 2) >= abs(cy - height / 2):
        return "left" if cx < width / 2 else "right"
    return "top" if cy < height / 2 else "bottom"


def caption_video(frames, background=BACKGROUND, max_jump=None, move_threshold=0.5):
    """Detect, track and caption objects across frames; returns captions, tracks and elapsed seconds."""
    started = time.perf_counter()
    tracks = track_objects(frames, background=background, max_jump=max_jump)
    events = []
    order = 0

    def add(frame_index, text):
        nonlocal order
        events.append((frame_index, order, text))
        order += 1

    for index, grid in enumerate(frames):
        detections = detect_objects(grid, background)
        if not detections:
            add(index, f"frame {index}: 0 objects visible")
            continue
        counts = {}
        for det in detections:
            key = f"{color_name(det.color)} {det.label}"
            counts[key] = counts.get(key, 0) + 1
        summary = ", ".join(f"{n} {key}" for key, n in sorted(counts.items()))
        noun = "object" if len(detections) == 1 else "objects"
        add(index, f"frame {index}: {len(detections)} {noun} visible ({summary})")

    width = len(frames[0][0]) if frames and frames[0] else 0
    height = len(frames[0]) if frames else 0

    for track in tracks:
        name = f"{color_name(track.color)} {track.label}"
        for step, (frame_index, det) in enumerate(zip(track.frames, track.detections)):
            if step == 0:
                region = _region(det.centroid[0], det.centroid[1], width, height)
                add(frame_index, f"frame {frame_index}: {name} appears at {region}")
            else:
                movement = _motion(track.detections[step - 1], det, move_threshold)
                add(frame_index, f"frame {frame_index}: {name} {movement}")
        if track.frames[-1] < len(frames) - 1:
            exit_frame = track.frames[-1] + 1
            side = _exit_side(track.detections[-1], width, height)
            add(exit_frame, f"frame {exit_frame}: {name} exits at the {side}")

    events.sort(key=lambda event: (event[0], event[1]))
    captions = [text for _, _, text in events]
    elapsed = time.perf_counter() - started
    return CaptionResult(captions, tracks, elapsed)
