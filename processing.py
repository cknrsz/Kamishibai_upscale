from __future__ import annotations

import time
from collections import Counter

import media
from common import LOG, MediaError, phase
from reuse import classify


def process_segment(frames, source, scale, encoding, reuse, backend, work, target):
    started = time.monotonic()
    original = work / "representatives.nut"
    upscaled = work / "upscaled.nut"
    mapping = []
    stats = dict.fromkeys(("decode_s", "detect_s", "infer_s", "cache_s",
                           "encode_s", "total_s"), 0.0)

    # 生成器消耗的解码时间与检测时间分别记账。
    def decoded():
        iterator = iter(frames)
        while True:
            start = time.monotonic()
            frame = next(iterator, None)
            stats["decode_s"] += time.monotonic() - start
            if frame is None:
                return
            yield frame

    with phase("解码、重复帧检测与无损代表帧写入"):
        start = time.monotonic()
        with media.lossless_writer(original, source.size, source.fps) as writer:
            decisions = iter(classify(decoded(), source.size, reuse))
            while True:
                begin = time.monotonic()
                before_decode = stats["decode_s"]
                result = next(decisions, None)
                stats["detect_s"] += max(0, time.monotonic() - begin
                                         - (stats["decode_s"] - before_decode))
                if result is None:
                    break
                frame, representative, decision = result
                mapping.append([representative, decision])
                if decision == "infer":
                    writer.write(frame)
        stats["cache_s"] = max(0, time.monotonic() - start - stats["decode_s"] - stats["detect_s"])
        counts = Counter(action for _, action in mapping)
        if not mapping:
            raise MediaError("分段为空")

    with phase(f"Video2X 实际推理 x{scale}，共 {counts['infer']} 帧"):
        start = time.monotonic()
        backend.infer(original, upscaled, scale)
        stats["infer_s"] = time.monotonic() - start
    original.unlink()
    size = media.output_size(source.size, scale)
    internal = media.describe(upscaled)
    internal_stream = media.video_stream(internal)
    if internal["format"]["format_name"] != "nut":
        raise MediaError("Video2X 无损输出容器不是 NUT")
    if (internal_stream["codec_name"], internal_stream["pix_fmt"],
        internal_stream["width"], internal_stream["height"]) != ("ffv1", "yuv420p", *size):
        raise MediaError("Video2X 无损输出的像素格式、尺寸或编码异常")
    with phase("按原始帧编号还原并编码"):
        start = time.monotonic()
        cache_before = stats["cache_s"]
        with media.encoder_pipe(target, source, scale, encoding, len(mapping)) as writer:
            with media.raw_reader(upscaled) as reader:
                for _, decision in mapping:
                    begin = time.monotonic()
                    if decision == "infer":
                        upscaled_frame = media.read_frame(reader, media.frame_bytes(size))
                    stats["cache_s"] += time.monotonic() - begin
                    writer.write(upscaled_frame)
                if reader.read(1):
                    raise MediaError("超分结果包含额外帧")
        # 写入背压和收尾等待均计入编码。
        stats["encode_s"] = max(0, time.monotonic() - start -
                                (stats["cache_s"] - cache_before))
    upscaled.unlink()
    stats.update(frames=len(mapping), inferences=counts["infer"], exact=counts["exact"],
                 approximate=counts["approximate"], reuse_rate=1 - counts["infer"] / len(mapping),
                 total_s=time.monotonic() - started, speedup_vs_off=None)
    LOG.info("分段运行统计 %s", stats)
    return mapping, stats
