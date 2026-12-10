from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import islice


@dataclass(frozen=True)
class Reuse:
    mode: str = "off"
    anchors: int = 2
    max_luma_delta: int = 1
    max_changed_per_10000: int = 10
    max_changes_per_tile: int = 2
    tile: int = 8
    max_neighbor_gradient: int = 1

    def __post_init__(self):
        if self.mode not in {"off", "exact", "conservative"}:
            raise ValueError(f"未知重复帧模式：{self.mode}")
        if (self.anchors < 2 or self.tile < 4 or self.max_luma_delta != 1
                or not 1 <= self.max_changes_per_tile <= 2
                or not 1 <= self.max_changed_per_10000 <= 10
                or not 0 <= self.max_neighbor_gradient <= 1):
            raise ValueError("保守模式的阈值超出已限定的范围")


def sparse_luma_error(reference, frame, width, height, config):
    """只允许平坦区域内零散的单级亮度误差。"""
    luma_end = width * height
    if reference[luma_end:] != frame[luma_end:]:
        return False
    limit = max(1, luma_end * config.max_changed_per_10000 // 10_000)
    changes = {}
    tiles = {}
    for y in range(height):
        start = y * width
        ref_row = reference[start:start + width]
        frame_row = frame[start:start + width]
        if ref_row == frame_row:
            continue
        for x, (before, after) in enumerate(zip(ref_row, frame_row)):
            delta = after - before
            if delta == 0:
                continue
            if (abs(delta) > config.max_luma_delta or len(changes) >= limit
                    or x in (0, width - 1) or y in (0, height - 1)):
                return False
            center = start + x
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (1, -1), (-1, 1), (1, 1)):
                if ((x + dx, y + dy) in changes or
                        abs(reference[center + dx + dy * width] - before)
                        > config.max_neighbor_gradient):
                    return False
            tile = x // config.tile, y // config.tile
            tiles[tile] = tiles.get(tile, 0) + 1
            if tiles[tile] > config.max_changes_per_tile:
                return False
            changes[x, y] = delta
    return bool(changes)


def classify(frames, size, config):
    """产生 (实际原始帧, 代表帧的局部编号, 决策)。代表编号单调。"""
    if config.mode == "off":
        for index, frame in enumerate(frames):
            yield frame, index, "infer"
        return

    frames = iter(frames)
    lookahead = config.anchors if config.mode == "conservative" else 0
    window = deque(islice(frames, lookahead + 1))
    representative = None
    index = 0
    exact_history = 0
    while window:
        frame = window.popleft()
        if frame == representative:
            exact_history += 1
            yield frame, representative_index, "exact"
        elif (lookahead and exact_history >= lookahead and len(window) == lookahead
              and all(future == representative for future in window)
              and sparse_luma_error(representative, frame, *size, config)):
            exact_history = 0
            yield frame, representative_index, "approximate"
        else:
            representative, representative_index = frame, index
            exact_history = 1
            yield frame, index, "infer"
        next_frame = next(frames, None)
        if next_frame is not None:
            window.append(next_frame)
        index += 1


def validate_mapping(mapping, count, mode):
    if not isinstance(mapping, list) or len(mapping) != count:
        return False
    current = None
    for index, item in enumerate(mapping):
        if not isinstance(item, list) or len(item) != 2:
            return False
        ref, action = item
        if action == "infer" and ref == index:
            current = index
        elif not (current is not None and ref == current and
                  (mode in {"exact", "conservative"} and action == "exact" or
                   mode == "conservative" and action == "approximate")):
            return False
    return True
