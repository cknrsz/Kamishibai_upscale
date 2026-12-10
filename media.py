from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from threading import Thread

import config
from common import LOG, EnvironmentError, MediaError, command, phase

FFMPEG = [config.FFMPEG_COMMAND, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin"]
PROBE = [config.FFPROBE_COMMAND, "-v", "error", "-of", "json"]
COLORS = {
    "color_range": "-color_range",
    "color_space": "-colorspace",
    "color_transfer": "-color_trc",
    "color_primaries": "-color_primaries",
    "chroma_location": "-chroma_sample_location",
}
SIGNATURE = ("codec_name", "width", "height", "pix_fmt", "profile", "level",
             "has_b_frames", "sample_aspect_ratio", "field_order", *COLORS,
             "extradata_hash")
EMPTY = {None, "unknown", "unspecified", "N/A"}
FRAME_FIELDS = ("pts,best_effort_timestamp,duration,pkt_duration,key_frame,width,height,pix_fmt,"
                "interlaced_frame,color_range,color_space,color_transfer,color_primaries,"
                "chroma_location")


@dataclass(frozen=True)
class Segment:
    number: int
    start: int
    stop: int

    @property
    def count(self):
        return self.stop - self.start


def automatic_encoder_threads():
    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(1, (cpus or 1) - 2)


@dataclass(frozen=True)
class Encoding:
    codec: str = config.VIDEO_CODEC
    pixel_format: str = config.PIXEL_FORMAT
    crf: int = config.CRF
    preset: str = config.X264_PRESET
    refs: int = config.REFERENCE_FRAMES
    b_frames: int = config.MAX_B_FRAMES
    gop_seconds: int = 2
    threads: int | None = None
    cq: int = 20

    def parameters(self, fps):
        if self.codec not in {"libx264", "h264_nvenc"} or self.pixel_format != "yuv420p" or self.b_frames != 0:
            raise MediaError("分段编码要求 H.264、yuv420p、B 帧为 0")
        if not (1 <= self.refs <= 16 and self.gop_seconds > 0):
            raise MediaError("refs 或 GOP 超出支持范围")
        if self.threads is not None and (type(self.threads) is not int or self.threads < 1):
            raise MediaError("编码线程数须为正整数")
        options = asdict(self)
        if self.codec == "libx264":
            del options["cq"]
            options["threads"] = automatic_encoder_threads() if self.threads is None else self.threads
        else:
            if not 1 <= self.cq <= 51:
                raise MediaError("NVENC CQ 须在 1 至 51 之间")
            for key in ("crf", "refs", "threads"):
                del options[key]
            options.update(rc="vbr", bitrate=0, forced_idr=1)
        return options | {"gop": max(1, round(fps * self.gop_seconds)),
                          "open_gop": 0, "scenecut": 0,
                          "track_timescale": track_timescale(fps)}

    def ffmpeg_args(self, fps):
        options = self.parameters(fps)
        args = ["-c:v", self.codec, "-pix_fmt", "+" + self.pixel_format,
                "-preset", self.preset, "-g", options["gop"], "-bf", self.b_frames]
        if self.codec == "libx264":
            return args + ["-crf", self.crf, "-refs", self.refs,
                           "-x264-params", "open-gop=0:scenecut=0", "-threads", options["threads"]]
        return args + ["-rc", options["rc"], "-cq", self.cq, "-b:v", options["bitrate"],
                       "-forced-idr", options["forced_idr"], "-no-scenecut", 1, "-flags", "+cgop"]

    def check_available(self):
        if self.codec == "h264_nvenc":
            command([*FFMPEG, "-f", "lavfi", "-i", "color=s=640x360:r=24",
                     *self.ffmpeg_args(Fraction(24)), "-frames:v", 1, "-f", "null", "-"],
                    error=EnvironmentError, timeout=30)


@dataclass(frozen=True)
class Media:
    stream: dict
    info: dict
    fps: Fraction
    frames: int
    pts: tuple[int, ...]
    keyframes: tuple[int, ...] = ()

    @property
    def size(self):
        return self.stream["width"], self.stream["height"]

    @property
    def scale(self):
        return scale_for_height(self.size[1])

    @property
    def colors(self):
        return {key: self.stream[key] for key in COLORS if self.stream.get(key) not in EMPTY}


def output_paths(input_path: Path, output_dir: Path, scale: int) -> tuple[Path, Path]:
    extension = input_path.suffix if input_path.suffix.lower() in {".mp4", ".mkv"} else ".mkv"
    final_path = output_dir / f"{input_path.stem}_x{scale}{extension}"
    temp_path = final_path.with_name(f"{final_path.stem}.part{final_path.suffix}")
    return final_path, temp_path


def scan_directory(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def scale_for_height(height):
    return 4 if height < 540 else 2


def track_timescale(fps):
    return fps.numerator * max(1, (10_000 + fps.numerator - 1) // fps.numerator)


def output_size(size, scale):
    width, height = (value * scale for value in size)
    if width % 2 or height % 2:
        raise MediaError(f"输出 {width}×{height} 含奇数宽高，yuv420p 无法编码")
    return width, height


def segment_plan(frames, fps, seconds):
    length = max(1, round(fps * Fraction(str(seconds))))
    if seconds <= 0:
        raise MediaError("分段秒数须大于零")
    return [Segment(number, start, min(start + length, frames))
            for number, start in enumerate(range(0, frames, length))]


def probe(path, *args):
    return json.loads(command([*PROBE, *args, path]))


def describe(path):
    return probe(path, "-show_streams", "-show_format", "-show_chapters", "-show_data_hash", "sha256")


def video_stream(info):
    streams = [stream for stream in info["streams"] if stream["codec_type"] == "video"]
    if len(streams) != 1 or streams[0]["disposition"].get("attached_pic"):
        raise MediaError("仅支持一个主视频流，额外视频流或封面暂不支持")
    return streams[0]


def frame_rows(path):
    return probe(path, "-select_streams", "v:0", "-show_frames", "-show_entries",
                 f"frame={FRAME_FIELDS}").get("frames", [])


def timing(stream, rows, fps, *, source=False):
    tick = Fraction(stream["time_base"])
    step = 1 / fps
    if not rows or tick >= step / 2:
        raise MediaError("无视频帧，或时间基太粗，无法验证 CFR")
    if stream.get("start_pts") not in (0, None):
        raise MediaError("视频流具有非零起始时间戳")
    last = -1
    for index, row in enumerate(rows):
        pts = row.get("pts")
        if (pts is None or pts != row.get("best_effort_timestamp") or pts <= last
                or abs(pts * tick - index * step) > tick / 2):
            raise MediaError(f"VFR、非零起点或异常 PTS：帧 {index}，PTS {pts}，帧率 {fps}")
        if (row["width"], row["height"], row["pix_fmt"]) != (
                stream["width"], stream["height"], stream["pix_fmt"]):
            raise MediaError(f"帧 {index} 的编码尺寸或像素格式中途变化")
        if row.get("interlaced_frame"):
            raise MediaError("隔行扫描视频暂不支持")
        if source and any(row.get(key) not in EMPTY | {stream.get(key)} for key in COLORS):
            raise MediaError(f"帧 {index} 的色彩属性与流声明不一致")
        duration = row.get("duration", row.get("pkt_duration"))
        if duration and abs(duration * tick - step) > tick:
            raise MediaError(f"帧 {index} 的显示时长异常")
        last = pts
    declared = stream.get("duration_ts")
    if declared is not None and abs(declared * tick - len(rows) * step) > tick:
        raise MediaError("视频流声明的时长与 CFR 帧数不符")


def inspect_source(path):
    info = describe(path)
    stream = video_stream(info)
    output_size((stream["width"], stream["height"]), scale_for_height(stream["height"]))
    if stream["pix_fmt"] != "yuv420p" or stream.get("field_order") not in EMPTY | {"progressive"}:
        raise MediaError("仅支持 8 位渐进 yuv420p 解码帧")
    if stream.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
        raise MediaError("HDR 传输函数暂不支持")
    if stream.get("color_range") not in EMPTY | {"tv"}:
        raise MediaError("全范围 YUV 暂不支持")
    if stream.get("side_data_list") or stream.get("tags", {}).get("rotate", "0") != "0":
        raise MediaError("显示旋转、HDR 或其他视频流 side data 暂不支持")
    if any(item["codec_type"] not in {"video", "audio", "subtitle", "attachment"}
           for item in info["streams"]):
        raise MediaError("发现数据流或其他无法保真的媒体流")
    try:
        fps = Fraction(stream["avg_frame_rate"])
        nominal = Fraction(stream["r_frame_rate"])
    except (ValueError, ZeroDivisionError, KeyError) as exc:
        raise MediaError("无法得到可信的有理数帧率") from exc
    if fps <= 0 or fps != nominal or fps.numerator > 120_000:
        raise MediaError(f"帧率声明不兼容：avg={fps}，r={nominal}")
    rows = frame_rows(path)
    timing(stream, rows, fps, source=True)
    return Media(stream, info, fps, len(rows), tuple(row["pts"] for row in rows),
                 tuple(index for index, row in enumerate(rows) if row.get("key_frame")))


def frame_bytes(size):
    width, height = size
    return width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)


def report_encoding_progress(message):
    LOG.info("%s", message)


def progress_bar(count, total):
    fraction = min(count / total, 1)
    filled = int(16 * fraction)
    return f"{'█' * filled}{'░' * (16 - filled)} {fraction:6.1%}"


def ffmpeg_progress(stream):
    fields = {}
    with stream:
        for line in stream:
            key, _, value = line.decode("ascii", "replace").strip().partition("=")
            fields[key] = value.strip()
            if key == "progress":
                yield fields
                fields = {}


def read_encoding_progress(stream, codec, total):
    for fields in ffmpeg_progress(stream):
        frame = fields.get("frame", "0")
        speed = fields.get("speed", "N/A")
        message = f"编码 {codec} · frame={frame}/{total} ({speed})"
        if fields["progress"] == "end":
            message += " · 编码完成"
        report_encoding_progress(message)


def read_mux_progress(stream, total):
    for fields in ffmpeg_progress(stream):
        frame = fields.get("frame", "0")
        if frame.isdecimal():
            count = min(int(frame), total)
            status = " · 正在完成封装" if count == total else ""
            report_encoding_progress(f"封装成片  {progress_bar(count, total)}  {count}/{total} 帧{status}")


@contextmanager
def media_pipe(args, *, write=False, progress=None):
    args = list(map(str, args))
    LOG.debug("%s", args)
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE if write else subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL if write and progress is None else subprocess.PIPE,
                                stderr=errors)
        pipe = proc.stdin if write else proc.stdout
        reporter = None
        try:
            if progress is not None:
                reporter = Thread(target=read_encoding_progress, args=(proc.stdout, *progress))
                reporter.start()
            yield pipe
            pipe.close()
            status = proc.wait()
            errors.seek(0)
            detail = errors.read().decode("utf-8", "replace")
            if status or detail:
                raise MediaError(f"FFmpeg 管道错误 ({status})：{detail[-4000:]}")
        except BaseException as exc:
            proc.kill()
            try:
                pipe.close()
            except BrokenPipeError:
                pass
            proc.wait()
            if isinstance(exc, BrokenPipeError):
                errors.seek(0)
                raise MediaError(errors.read().decode("utf-8", "replace")[-4000:]) from exc
            raise
        finally:
            if reporter is not None:
                reporter.join()


def raw_args(size, fps):
    width, height = size
    return ["-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0"]


def raw_reader(path, count=None):
    limit = [] if count is None else ["-frames:v", str(count)]
    return media_pipe([*FFMPEG, "-noautorotate", "-i", path, "-map", "0:v:0",
                       *limit, "-fps_mode", "passthrough", "-threads", "1",
                       "-c:v", "rawvideo", "-pix_fmt", "+yuv420p", "-f", "rawvideo", "pipe:1"])


def read_frame(pipe, size):
    data = pipe.read(size)
    if len(data) != size:
        raise MediaError(f"原始帧读取不完整：{len(data)}/{size} B")
    return data


def lossless_writer(path, size, fps):
    return media_pipe([*FFMPEG, *raw_args(size, fps), "-fps_mode", "passthrough", "-c:v", "ffv1",
                       "-level", "3", "-slicecrc", "1", "-threads", "2", "-f", "nut", path],
                      write=True)


def encoder_arguments(media, scale, encoding):
    options = encoding.parameters(media.fps)
    sar = media.stream.get("sample_aspect_ratio")
    sar = sar.replace(":", "/") if sar not in EMPTY | {"0:1"} else "1/1"
    color = [item for key, value in media.colors.items() for item in (COLORS[key], value)]
    frame_tags = ["range=limited"] if media.colors.get("color_range") == "tv" else []
    frame_tags += [f"{COLORS[key][1:]}={value}" for key, value in media.colors.items()
                   if key in {"color_space", "color_transfer", "color_primaries"}]
    filters = f"setsar={sar}:max=65535"
    if frame_tags:
        filters += ",setparams=" + ":".join(frame_tags)
    vui = ["-bsf:v", "h264_metadata=video_full_range_flag=0"] if "color_range" in media.colors else []
    return [
        *raw_args(output_size(media.size, scale), media.fps),
        "-vf", filters, "-fps_mode", "passthrough", *encoding.ffmpeg_args(media.fps),
        *color, *vui, "-video_track_timescale", options["track_timescale"],
    ]


def encoder_pipe(path, media, scale, encoding, count):
    report_encoding_progress(f"编码 {encoding.codec} · frame=0/{count} (启动中)")
    return media_pipe([*FFMPEG, "-progress", "pipe:1", "-stats_period", "0.5",
                       *encoder_arguments(media, scale, encoding), path],
                      write=True, progress=(encoding.codec, count))


def packets(path, selector=None, *, first=False):
    selection = [] if selector is None else ["-select_streams", selector]
    data = ["-show_data_hash", "sha256"]
    if first:
        data += ["-read_intervals", "%+#1", "-show_data"]
    return probe(path, *selection, *data, "-show_packets").get("packets", [])


def has_idr(path):
    first = packets(path, "v:0", first=True)
    if not first or "K" not in first[0]["flags"]:
        return False
    # 分段 MP4 和最终 Matroska 都使用四字节 AVCC NAL 长度。
    data = bytes.fromhex("".join(
        re.split(r"\s{2,}", line.split(": ", 1)[1])[0]
        for line in first[0]["data"].splitlines() if ": " in line
    ))
    offset = 0
    while offset + 4 < len(data):
        length = int.from_bytes(data[offset:offset + 4], "big")
        offset += 4
        if length == 0 or offset + length > len(data):
            return False
        if data[offset] & 31 == 5:
            return True
        offset += length
    return False


def validate_video(path, media, scale, count, *, segment=False):
    with phase(f"视频完整解码与时间戳校验 {path.name}"):
        info = describe(path)
        stream = video_stream(info)
        if (stream["width"], stream["height"]) != output_size(media.size, scale):
            raise MediaError("成片尺寸与计划不符")
        if (stream["codec_name"], stream["pix_fmt"], stream["has_b_frames"]) != ("h264", "yuv420p", 0):
            raise MediaError("成片编解码参数与计划不符")
        if Fraction(stream["avg_frame_rate"]) != media.fps:
            raise MediaError(f"输出帧率变化：{stream['avg_frame_rate']}，预期 {media.fps}")
        if (stream.get("sample_aspect_ratio") or "1:1") != (
                media.stream.get("sample_aspect_ratio") or "1:1"):
            raise MediaError("成片 SAR 与源流不符")
        for key, value in media.colors.items():
            if stream.get(key) != value:
                raise MediaError(f"成片 {key}={stream.get(key)}，预期 {value}")
        # 同一次解复用取得实际解码帧和压缩包摘要。
        scan = probe(path, "-select_streams", "v:0", "-show_frames", "-show_packets",
                     "-show_data_hash", "sha256", "-show_entries",
                     f"frame={FRAME_FIELDS}:packet=pts,dts,data_hash")
        rows, video_packets = [], []
        for item in scan.get("packets_and_frames", []):
            if item["type"] == "frame":
                rows.append(item)
            elif item["type"] == "packet":
                video_packets.append(item)
        if len(rows) != count:
            raise MediaError(f"实际帧数 {len(rows)}，预期 {count}")
        timing(stream, rows, media.fps)
        if not segment:
            src_tick = Fraction(media.stream["time_base"])
            dst_tick = Fraction(stream["time_base"])
            tolerance = max(src_tick, dst_tick) / 2
            for index, (pts, row) in enumerate(zip(media.pts, rows, strict=True)):
                if abs(pts * src_tick - row["pts"] * dst_tick) > tolerance:
                    raise MediaError(f"输出帧 {index} 的 PTS 与源不符")
        if segment and (not stream.get("extradata_hash") or not has_idr(path)
                        or len(info["streams"]) != 1
                        or Fraction(stream["time_base"]) != Fraction(1, track_timescale(media.fps))):
            raise MediaError("检查点缺少起始 IDR，或流及时间基不兼容")
        if len(video_packets) != count or any(
                item.get("pts") != row["pts"] or item.get("dts") != row["pts"]
                or "data_hash" not in item for item, row in zip(video_packets, rows)):
            raise MediaError("H.264 包顺序、PTS/DTS 或帧数不匹配")
        digest = hashlib.sha256()
        for item in video_packets:
            digest.update(bytes.fromhex(item["data_hash"].split(":")[1]))
        return info, {
            "actual_frames": len(rows),
            "stream": {key: stream.get(key) for key in (*SIGNATURE, "time_base", "avg_frame_rate")},
            "packet_sha256": digest.hexdigest(),
        }, video_packets


def valid_evidence(evidence, media, scale, count, *, segment=False):
    stream = evidence["stream"]
    expected = {"codec_name": "h264", "pix_fmt": "yuv420p", "has_b_frames": 0} | media.colors
    return (evidence["actual_frames"] == count
            and re.fullmatch(r"[a-f0-9]{64}", evidence["packet_sha256"]) is not None
            and all(key in stream for key in (*SIGNATURE, "time_base", "avg_frame_rate"))
            and all(stream[key] == value for key, value in expected.items())
            and (stream["width"], stream["height"]) == output_size(media.size, scale)
            and Fraction(stream["avg_frame_rate"]) == media.fps
            and (stream["sample_aspect_ratio"] or "1:1") ==
            (media.stream.get("sample_aspect_ratio") or "1:1")
            and (not segment or bool(stream["extradata_hash"]) and
                 Fraction(stream["time_base"]) == Fraction(1, track_timescale(media.fps))))


def remux(source, segments, plan, target, media):
    # 清单使用固定生成的 ASCII 相对文件名。按累计时间取整，避免逐段误差累积。
    manifest = target.with_name("segments.ffconcat")
    lines = ["ffconcat version 1.0"]
    last_us = 0
    for path, segment in zip(segments, plan, strict=True):
        if path.parent != manifest.parent or not re.fullmatch(r"[a-z0-9-]+\.mp4", path.name):
            raise MediaError(f"拼接路径异常：{path}")
        end_us = round(segment.stop * 1_000_000 / media.fps)
        lines += [f"file {path.name}", f"duration {(end_us - last_us) / 1_000_000:.6f}"]
        last_us = end_us
    manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
    mux_video(source, ["-f", "concat", "-safe", "1", "-auto_convert", "0", "-i", manifest],
              target, media)


def mux_video(source, video_input, target, media, *, write_video=None):
    args = [*FFMPEG, "-copyts", *video_input, "-i", source, "-map", "0:v:0"]
    video = media.stream
    args += [arg for stream in media.info["streams"] if stream is not video
             for arg in ("-map", f"1:{stream['index']}")]
    args += ["-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
             "-avoid_negative_ts", "disabled"]
    for index, stream in enumerate([video, *other_streams(media.info)]):
        enabled = "+".join(key for key, value in stream["disposition"].items() if value)
        args += [f"-map_metadata:s:{index}", f"1:s:{stream['index']}",
                 f"-disposition:{index}", enabled or "0"]
    if target.suffix.lower() == ".mp4":
        args += ["-video_track_timescale", track_timescale(media.fps), "-use_editlist", "1"]
    with phase("最终拼接与媒体流封装"):
        if write_video is None:
            command([*args, target])
            return
        args += ["-stats_period", "1", "-progress", "pipe:1"]
        report_encoding_progress(f"封装成片  {progress_bar(0, media.frames)}  0/{media.frames} 帧")
        with tempfile.TemporaryFile(dir=target.parent) as errors:
            proc = subprocess.Popen(list(map(str, [*args, target])), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=errors)
            reporter = Thread(target=read_mux_progress, args=(proc.stdout, media.frames))
            pipe_error = None
            try:
                reporter.start()
                try:
                    with proc.stdin:
                        write_video(proc.stdin)
                except BrokenPipeError as exc:
                    pipe_error = exc
                status = proc.wait()
                errors.seek(0)
                diagnostics = errors.read().decode("utf-8", "replace")
                if status or diagnostics or pipe_error:
                    failure = MediaError(diagnostics.strip() or "最终封装管道提前关闭")
                    failure.exit_code = status
                    raise failure from pipe_error
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if reporter.ident is not None:
                    reporter.join()


def other_streams(info):
    return [stream for stream in info["streams"] if stream["codec_type"] != "video"]


def tags(stream):
    # 容器自动生成的字段会随原始视频包被替换而变化。
    generated = {"encoder", "duration", "major_brand", "minor_version", "compatible_brands",
                 "handler_name", "vendor_id"}
    return {key.lower(): value for key, value in stream.get("tags", {}).items()
            if key.lower() not in generated and (key.lower(), value) != ("language", "und")}


def verify_mux(source, output, media, info):
    def verify_tags(left, right, context):
        if any(tags(right).get(k) != v for k, v in tags(left).items()):
            raise MediaError(f"{context} 标签无法在目标容器保持")

    verify_tags(media.info["format"], info["format"], "容器")
    source_chapters = media.info.get("chapters", [])
    output_chapters = info.get("chapters", [])
    if len(source_chapters) != len(output_chapters):
        raise MediaError("章节数量变化")
    for left, right in zip(source_chapters, output_chapters, strict=True):
        lt, rt = Fraction(left["time_base"]), Fraction(right["time_base"])
        if any(abs(left[k] * lt - right[k] * rt) > rt / 2 for k in ("start", "end")):
            raise MediaError("章节时间戳变化")
        verify_tags(left, right, "章节")

    before, after = other_streams(media.info), other_streams(info)
    if len(before) != len(after):
        raise MediaError("音轨、字幕或附件数量发生变化")
    kinds = {stream["codec_type"] for stream in before}
    src_packets = [packet for kind in sorted(kinds & {"audio", "subtitle"})
                   for packet in packets(source, kind[0])]
    dst_packets = [packet for kind in sorted(kinds & {"audio", "subtitle"})
                   for packet in packets(output, kind[0])]
    for left, right in zip([media.stream, *before], [video_stream(info), *after], strict=True):
        if left["codec_type"] != right["codec_type"] or left["disposition"] != right["disposition"]:
            raise MediaError(f"媒体流 {left['index']} 类型或 disposition 发生变化")
        verify_tags(left, right, f"媒体流 {left['index']}")
        if left["codec_type"] == "video":
            continue
        for key in ("codec_name", "extradata_hash", "channels", "sample_rate", "channel_layout"):
            if left.get(key) != right.get(key):
                raise MediaError(f"媒体流 {left['index']} 的 {key} 发生变化")
        if left["codec_type"] == "attachment":
            continue
        lt, rt = Fraction(left["time_base"]), Fraction(right["time_base"])
        src = [p for p in src_packets if p["stream_index"] == left["index"]]
        dst = [p for p in dst_packets if p["stream_index"] == right["index"]]
        if len(src) != len(dst):
            raise MediaError(f"媒体流 {left['index']} 的包数发生变化")
        for a, b in zip(src, dst, strict=True):
            if any(a.get(k) != b.get(k) for k in ("data_hash", "side_data_list")):
                raise MediaError(f"媒体流 {left['index']} 的包数据或延迟/修剪信息发生变化")
            for key in ("pts", "dts", "duration"):
                x, y = a.get(key), b.get(key)
                tolerance = rt / 2 if key != "duration" else rt
                if ((x is None) != (y is None) or
                        x is not None and abs(x * lt - y * rt) > tolerance):
                    raise MediaError(f"媒体流 {left['index']} 的 {key} 无法保持")
