"""One inference session and one H.264 encoder per video and runtime."""
from __future__ import annotations

import bisect
import math
import os
import shutil
import subprocess
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path

import fmp4, media
from common import LOG, MediaError
from reuse import sparse_luma_error


SPACE_WAIT_SECONDS = 60
mae_match = None  # Installed by the Notebook when its adjacent-frame MAE mode is selected.


class SpoolFull(MediaError):
    pass


class Processes:
    def __init__(self, work):
        self.work = work
        self.children = {}
        self.lock = threading.Lock()
        self.stopped = False

    def start(self, name, args, *, merge_stdout=False, priority=0, **kwargs):
        with self.lock:
            if self.stopped:
                raise MediaError("流水线已停止")
            path = self.work / f"{name}.log"
            args = list(map(str, args))
            if priority and os.name == "posix" and shutil.which("nice"):
                args = ["nice", "-n", str(priority), *args]
            LOG.debug("%s", args)
            with path.open("wb") as errors:
                if merge_stdout:
                    kwargs["stdout"] = errors
                proc = subprocess.Popen(args, stderr=errors, **kwargs)
            self.children[name] = proc, path
            return proc

    def check(self, name, validate=None, *, concise=False):
        proc, path = self.children[name]
        status = proc.wait()
        if self.stopped:
            raise Stopped
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - 32768))
            diagnostics = file.read()
        try:
            if validate is not None:
                validate(status, diagnostics)
            elif status or diagnostics:
                detail = diagnostics.decode("utf-8", "replace").strip()
                if concise and detail:
                    detail = detail.splitlines()[-1].removeprefix("common.")
                raise MediaError(f"{name}：{detail}" if detail else f"{name} 提前退出")
        except Exception as exc:
            exc.exit_code = status
            LOG.error("%s exit=%s\n%s", name, status, path.read_text(errors="replace"))
            raise

    def stop(self):
        with self.lock:
            self.stopped = True
            for proc, _ in self.children.values():
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass

    def close(self):
        self.stop()
        for proc, _ in self.children.values():
            proc.wait()
            for handle in (proc.stdin, proc.stdout):
                if handle is not None:
                    handle.close()


def source_reader(processes, name, path, source, start, count=None):
    seek, filters = [], []
    if start:
        keys = source.keyframes
        key_at = bisect.bisect_right(keys, start) - 1
        index = keys[key_at] if key_at >= 0 else 0
        time_base = Fraction(source.stream["time_base"])
        # Seek slightly before the keyframe to avoid discarding it on timestamp rounding.
        micros = max(0, int(source.pts[index] * time_base * 1_000_000) - 1000)
        seek = ["-ss", f"{micros // 1_000_000}.{micros % 1_000_000:06d}"]
        filters = ["-vf", f"trim=start_pts={source.pts[start]}"]
    limit = [] if count is None else ["-frames:v", count]
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus or 1, int(quota) / int(period))
    except (OSError, ValueError):
        pass
    threads = 2 if not limit and (cpus or 1) >= 4 else 1
    return processes.start(name, [
        *media.FFMPEG, "-filter_threads", "1", "-copyts", *seek, "-threads", threads,
        "-noautorotate", "-i", path, "-map", "0:v:0",
        *filters, *limit, "-fps_mode", "passthrough", "-threads", "1",
        "-c:v", "rawvideo", "-pix_fmt", "+yuv420p", "-f", "rawvideo", "pipe:1",
    ], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout


def classify_from(frames, source, reuse, start, ref, anchor, previous, history):
    approximate = reuse.mode == "conservative"
    mae = approximate and hasattr(reuse, "global_mae_threshold")
    lookahead = reuse.anchors if approximate and not mae else 0
    frames = iter(frames)
    window = deque()
    for _ in range(lookahead + 1):
        frame = next(frames, None)
        if frame is not None:
            window.append(frame)
    index = start
    while window:
        frame = window.popleft()
        if mae and previous is not None and (frame == previous or
                                             mae_match(previous, frame, source.size, reuse)):
            action = "exact" if frame == anchor else "approximate"
        elif not mae and reuse.mode != "off" and frame == anchor:
            action = "exact"
            history = min(history + 1, lookahead)
        elif (lookahead and history >= lookahead and len(window) == lookahead
              and all(item == anchor for item in window)
              and sparse_luma_error(anchor, frame, *source.size, reuse)):
            action, history = "approximate", 0
        else:
            anchor, ref = frame, index
            action, history = "infer", 1
        yield index, ref, action, history, frame
        previous = frame
        index += 1
        following = next(frames, None)
        if following is not None:
            window.append(following)


def start_inference(processes, backend, source, work, *, input_stream=None):
    raw_output = getattr(backend, "raw_stream_output", False)
    if hasattr(backend, "stream_command"):
        inference = processes.start("inference", backend.stream_command(source.scale),
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        intake, output = inference.stdin, inference.stdout
    else:
        input_read, input_write = os.pipe()
        output_read, output_write = os.pipe()
        try:
            original, upscaled = work / "infer-in.nut", work / "infer-out.nut"
            original.symlink_to(f"/proc/self/fd/{input_read}")
            upscaled.symlink_to(f"/proc/self/fd/{output_write}")
            options = {"raw_transport": True} if raw_output else {}
            args, _ = backend.inference_arguments(original, upscaled, source.scale, **options)
            if "--log-level" in args:
                args[args.index("--log-level") + 1] = "info"
            # Video2X polls stdin for keyboard input even with its progress disabled.
            processes.start("inference", args, stdin=subprocess.DEVNULL, merge_stdout=True,
                            pass_fds=(input_read, output_write), cwd=backend.model_root, env=backend.env)
        except BaseException:
            os.close(input_write)
            os.close(output_read)
            raise
        finally:
            os.close(input_read)
            os.close(output_write)
        intake = os.fdopen(input_write, "wb")
        output = os.fdopen(output_read, "rb")
    try:
        try:
            feed = processes.start("representatives", [
                *media.FFMPEG, *media.raw_args(source.size, source.fps), "-fps_mode", "passthrough",
                "-c:v", "copy",
                "-flush_packets", "1", "-f", "nut", "pipe:1",
            ], stdin=subprocess.PIPE if input_stream is None else input_stream, stdout=intake)
        finally:
            intake.close()
        codec = ["-c:v", "copy"] if raw_output else [
            "-threads", "1", "-c:v", "rawvideo", "-pix_fmt", "+yuv420p"]
        decoder = processes.start("inference-decode", [
            *media.FFMPEG, "-f", "nut", "-analyzeduration", "1", "-probesize", "32",
            "-threads", "1", "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough",
            *codec, "-f", "rawvideo", "pipe:1",
        ], stdin=output, stdout=subprocess.PIPE)
    finally:
        output.close()
    return feed.stdin, decoder.stdout



class Stopped(Exception):
    pass


class Activity:
    """Track explicit waits separately from processing and subprocess I/O."""

    def __init__(self):
        self.started = time.monotonic()
        self.ended = None
        self.reason = ""
        self.since = self.started
        self.waits = Counter()
        self.lock = threading.Lock()

    @contextmanager
    def waiting(self, reason):
        with self.lock:
            self.reason, self.since = reason, time.monotonic()
        try:
            yield
        finally:
            with self.lock:
                self.waits[reason] += time.monotonic() - self.since
                self.reason = ""

    def finish(self):
        with self.lock:
            self.ended = time.monotonic()

    def stats(self, count):
        with self.lock:
            now = self.ended or time.monotonic()
            elapsed = now - self.started
            waits = dict(self.waits)
            if self.reason:
                waits[self.reason] = waits.get(self.reason, 0) + now - self.since
            state = "完成" if self.ended else self.reason or "运行中"
        active = max(0, elapsed - sum(waits.values()))
        return {"count": count, "active_s": active, "wait_s": sum(waits.values()),
                "waits": waits, "active_fps": count / max(active, .001),
                "wall_fps": count / max(elapsed, .001), "state": state}


def copy_bytes(reader, writer, size):
    while size:
        block = reader.read(min(size, 1024**2))
        if not block:
            raise MediaError(f"子进程输出截断，缺少 {size:,} B")
        writer.write(block)
        size -= len(block)


def check_inference(processes, backend, scale, *, decoder=True):
    check = getattr(backend, "check_inference", None)
    processes.check("inference", None if check is None else
                    lambda status, detail: check(status, detail, scale))
    if decoder:
        processes.check("inference-decode")


def isolated_inference(path, source, backend, work):
    """Measure the same inference transport with input decoding and H.264 off the clock."""
    processes = Processes(work)
    try:
        raw = work / "isolated-source.yuv"
        size = media.frame_bytes(source.size)
        with source_reader(processes, "source", path, source, 0) as reader, raw.open("wb") as target:
            copy_bytes(reader, target, size * source.frames)
            if reader.read(1):
                raise MediaError("独立超分对照样本帧数已变化")
        processes.check("source")
        started = time.monotonic()
        with raw.open("rb") as input_stream:
            _, reader = start_inference(processes, backend, source, work, input_stream=input_stream)
            with reader, open(os.devnull, "wb") as discard:
                try:
                    size = media.frame_bytes(media.output_size(source.size, source.scale))
                    copy_bytes(reader, discard, size * source.frames)
                except MediaError:
                    check_inference(processes, backend, source.scale)
                    raise
                if reader.read(1):
                    raise MediaError("独立超分返回了额外的帧")
            check_inference(processes, backend, source.scale)
            processes.check("representatives")
        return time.monotonic() - started
    finally:
        processes.close()


def time_label(seconds):
    if seconds is None:
        return "—"
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Pipeline:
    def __init__(self, source, work, journal, reserve, persist_complete):
        self.source, self.work, self.journal = source, work, journal
        self.saved = journal.state
        self.start = self.saved["encoded"]
        self.input_size = media.frame_bytes(source.size)
        self.output_size = media.frame_bytes(media.output_size(source.size, source.scale))
        self.reserve = reserve
        # Leave room for an upscaled frame and for the encoder to emit a fragment
        # even when detection has filled the remainder with source representatives.
        self.fragment_room = max(64 * 1024**2, 2 * self.output_size)
        self.changed = threading.Condition()
        self.urgent = threading.Event()
        self.finished = threading.Event()
        self.failure = None
        self.detected = self.encoded = self.committed = self.start
        self.recovered = []
        self.detection_restored = self.detection_saved = self.start
        self.sequence, self.dts = self.saved["sequence"], self.saved["dts"]
        self.mapping = []
        self.requests = []
        self.detect_done = False
        self.outputs = set()
        self.inferred = 0
        self.encoder_position = 0
        self.totals = Counter(self.saved["totals"])
        self.fragments = deque()
        self.size = self.peak = self.reserved = 0
        self.init = journal.init_path.read_bytes() if self.start else None
        self.persist_complete = persist_complete
        self.started = time.monotonic()
        self.activity = {name: Activity() for name in ("判重", "超分", "编码", "推理供帧", "碎片收集")}
        self.uploaded_bytes = self.peak_backlog = 0
        self.upload_s = self.backlog = 0
        self.uploading = False
        self.samples = []
        self.previous_cpu = None
        self.local_commits = deque()

    def cancel(self, exc):
        with self.changed:
            if self.failure is not None:
                return False
            self.failure = exc
            self.changed.notify_all()
        self.urgent.set()
        return True

    def wait(self, test, stage, reason):
        # Caller holds the condition and consumes the state before releasing it.
        if not test() and self.failure is None:
            with self.activity[stage].waiting(reason):
                self.changed.wait_for(lambda: self.failure is not None or test())
        if self.failure is not None:
            raise Stopped

    def remove(self, path, size):
        # Caller holds the condition.
        path.unlink()
        self.size -= size
        self.changed.notify_all()

    @contextmanager
    def allocate(self, path, size, stage, headroom=0):
        with self.changed:
            required = self.reserve + headroom + size
            deadline = time.monotonic() + SPACE_WAIT_SECONDS

            def room():
                return shutil.disk_usage(self.work).free - self.reserved >= required

            if not room() and self.failure is None:
                with self.activity[stage].waiting("等待本地磁盘空间"):
                    while not room() and self.failure is None:
                        if self.local_commits:
                            generation, parts = self.local_commits.popleft()
                            del self.journal.local_media[generation]
                            for part, length in parts:
                                self.remove(part, length)
                            continue
                        self.urgent.set()
                        left = deadline - time.monotonic()
                        if left <= 0:
                            available = shutil.disk_usage(self.work).free - self.reserved
                            raise SpoolFull(f"本地空间不足：可用 {available:,} B，需要 {required:,} B；"
                                            f"{SPACE_WAIT_SECONDS:g} 秒内未能释放足够空间")
                        self.changed.wait(min(left, 1))
            if self.failure is not None:
                raise Stopped
            self.reserved += size
        try:
            with path.open("xb") as writer:
                yield writer
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        else:
            with self.changed:
                self.size += size
                self.peak = max(self.peak, self.size)
        finally:
            with self.changed:
                self.reserved -= size
                self.changed.notify_all()

    def raw(self, ref, *, upscaled=False):
        return self.work / f"{'sr' if upscaled else 'rep'}-{ref}.yuv"

    def request(self, ref, frame):
        headroom = self.fragment_room + self.output_size
        with self.allocate(self.raw(ref), self.input_size, "判重", headroom) as writer:
            writer.write(frame)
        with self.changed:
            self.requests.append(ref)
            self.changed.notify_all()

    def representative(self, position, stage):
        with self.changed:
            self.wait(lambda: position < len(self.requests) or self.detect_done,
                      stage, "等待判重发现代表帧")
            return self.requests[position] if position < len(self.requests) else None

    def collect(self, stream, step):
        first, second = fmp4.read_box(stream), fmp4.read_box(stream)
        if first is None or second is None or (first[0], second[0]) != (b"ftyp", b"moov"):
            raise MediaError("编码器未输出完整 fMP4 初始化信息")
        initial = first[1] + second[1]
        current = fmp4.Init.parse(initial)
        if current.timescale != media.track_timescale(self.source.fps):
            raise MediaError("fMP4 时间基与源帧率不兼容")
        with self.changed:
            if self.init is None:
                self.init = initial
            else:
                fmp4.Init.parse(self.init).compatible(current)
            offset = self.dts
        while fragment := fmp4.read_box(stream):
            data = fmp4.read_header(stream)
            if data is None or (fragment[0], data[0]) != (b"moof", b"mdat"):
                raise MediaError("编码器未输出完整的 moof/mdat")
            _, header, length = data
            sequence = self.sequence + 1
            size = len(fragment[1]) + length
            path = self.work / f"f-{sequence}.m4s"

            # Only the first H.264 sample is needed in memory for the IDR check.
            first_sample = b""

            def read_sample(count):
                nonlocal first_sample
                first_sample = stream.read(count)
                return first_sample

            moof, samples = fmp4.rewrite(fragment[1], header, length, read_sample, current,
                                         sequence, offset, self.dts, step)
            with self.allocate(path, size, "碎片收集") as writer:
                writer.write(moof)
                writer.write(header)
                writer.write(first_sample)
                copy_bytes(stream, writer, length - len(header) - len(first_sample))
            with self.changed:
                self.sequence = sequence
                self.dts += samples * step
                self.encoded += samples
                self.fragments.append((path, size, self.encoded, sequence, self.dts))
                self.backlog += size
                self.peak_backlog = max(self.peak_backlog, self.backlog)
                self.changed.notify_all()

    def commit(self, append, on_commit, processes):
        with self.changed:
            if not self.fragments or self.failure is not None:
                return
            if self.encoded == self.source.frames and not self.persist_complete:
                return
            start = self.committed - self.start
            end = self.encoded - self.start
            rows = self.mapping[start:end]
            # The encoder cannot emit a sample before its mapping is available.
            if len(rows) != end - start:
                raise MediaError("编码帧数超过已确认的源帧映射")
            ref, _, history = rows[-1]
            encoded, sequence, dts = self.encoded, self.sequence, self.dts
            parts = [(path, size) for path, size, *_ in self.fragments]
            self.uploading = True
        totals = Counter(self.journal.state["totals"])
        totals.update(action for _, action, _ in rows)
        snapshot = {"encoded": encoded, "ready": encoded, "rep": ref, "history": history,
                    "totals": dict(totals), "sequence": sequence, "dts": dts,
                    "mapping": [[rep, action] for rep, action, _ in rows]}
        started = time.monotonic()
        record = self.journal.commit(self.init, [part for part, _ in parts], snapshot,
                                     self.work, append=append, processes=processes)
        with self.changed:
            for _ in parts:
                self.fragments.popleft()
            self.local_commits.append((record["generation"], parts))
            self.committed = snapshot["encoded"]
            self.uploaded_bytes += record["media"]["size"]
            self.backlog -= record["media"]["size"]
            self.upload_s += time.monotonic() - started
            self.uploading = False
            self.changed.notify_all()
        on_commit(f"checkpoint:{self.committed}")

    def upload(self, interval, append, on_commit, processes):
        try:
            while self.failure is None:
                self.urgent.wait(interval)
                self.urgent.clear()
                self.save_detection(processes)
                self.commit(append, on_commit, processes)
                if self.finished.is_set():
                    # A last fragment can arrive during an upload already in progress.
                    self.save_detection(processes)
                    self.commit(append, on_commit, processes)
                    return
        finally:
            self.journal.close_writer()

    def save_detection(self, processes):
        with self.changed:
            if self.failure is not None or self.detected <= self.detection_saved:
                return
            start, end = self.detection_saved, self.detected
            rows = self.mapping[start - self.start:end - self.start]
        self.journal.commit_detection(start, [list(row) for row in rows], processes)
        with self.changed:
            self.detection_saved = end

    def sample_resources(self, backend):
        sample = {"t": round(time.monotonic() - self.started, 2)}
        try:
            fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
            ticks = list(map(int, fields))
            total, idle = sum(ticks), sum(ticks[3:5])
            if self.previous_cpu:
                last_total, last_idle = self.previous_cpu
                if total > last_total:
                    sample["cpu_percent"] = 100 * (1 - (idle - last_idle) / (total - last_total))
            self.previous_cpu = (total, idle)
        except (OSError, ValueError, IndexError):
            pass
        bus = getattr(backend, "telemetry_bus", None)
        if bus:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "-i", bus, "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, check=True, timeout=2, text=True)
                sample["gpu_percent"] = int(result.stdout.strip())
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        self.samples.append(sample)

    def metrics(self):
        with self.changed:
            counts = {"判重": max(0, self.detected - self.detection_restored), "超分": self.inferred,
                      "编码": self.encoded - self.start}
            return {"stages": {name: self.activity[name].stats(count) for name, count in counts.items()},
                    "inference_feed": self.activity["推理供帧"].stats(self.inferred),
                    "fragment_collection": self.activity["碎片收集"].stats(counts["编码"]),
                    "local_peak_bytes": self.peak, "drive_bytes": self.uploaded_bytes,
                    "drive_upload_s": self.upload_s,
                    "drive_bytes_per_s": self.uploaded_bytes / max(.001, self.upload_s),
                    "drive_peak_backlog_bytes": self.peak_backlog,
                    "totals": dict(self.totals),
                    "detection_saved": self.detection_saved,
                    "detection_restored": self.detection_restored,
                    "resource_samples": self.samples.copy()}

    def encoded_packets(self):
        progress = self.work / "encoder.progress"
        try:
            with progress.open("rb") as stream:
                stream.seek(max(0, progress.stat().st_size - 4096))
                lines = stream.read(4096).split(b"\n")
        except FileNotFoundError:
            return self.encoded
        for line in reversed(lines[:-1]):
            if line.startswith(b"frame=") and line[6:].strip().isdigit():
                return max(self.encoded, self.start + int(line[6:]))
        return self.encoded

    def report(self):
        packets = self.encoded_packets()
        with self.changed:
            detected, inferred = max(self.detected, self.detection_restored), self.inferred
            detection_saved, replaying = self.detection_saved, self.detected < self.detection_restored
            found, done = len(self.requests), self.detect_done
            ready_frames = 0
            if inferred:
                # Both the mapping and the completed representatives are in source order.
                last_ready_ref = self.requests[inferred - 1]
                ready_end = bisect.bisect_right(self.mapping, last_ready_ref, key=lambda row: row[0])
                ready_frames = ready_end - self.encoder_position
            exact, near = self.totals["exact"], self.totals["approximate"]
            cached, committed = self.size, self.committed
            uploading, backlog = self.uploading, self.backlog
        elapsed = time.monotonic() - self.started
        total = self.source.frames
        packets = min(total, packets)
        counts = {"判重": detected - self.detection_restored, "超分": inferred, "编码": packets - self.start}
        stages = {name: self.activity[name].stats(count) for name, count in counts.items()}
        if replaying and stages["判重"]["state"] == "运行中":
            stages["判重"]["state"] = "从原片读取已判重代表帧"
        collector_state = self.activity["碎片收集"].stats(0)["state"]
        if collector_state == "等待本地磁盘空间":
            stages["编码"]["state"] = collector_state

        def bar(label, count, maximum, provisional=False):
            stats = stages[label]
            remaining = None
            if provisional:
                progress = "判重中，工作量暂定"
            else:
                fraction = count / maximum if maximum else 1
                filled = int(16 * fraction)
                progress = f"{'█' * filled}{'░' * (16 - filled)} {fraction:6.1%}"
                if count >= maximum:
                    remaining = 0
                elif stats["active_s"] + stats["wait_s"] >= 3 and stats["wall_fps"] > 0:
                    remaining = math.ceil((maximum - count) / stats["wall_fps"])
            ready = f"  就绪帧数 {ready_frames}" if label == "编码" else ""
            return (f"{label}  {progress}  {count}/{maximum}  "
                    f"{stats['active_fps']:.2f} 工作 / {stats['wall_fps']:.2f} 吞吐 FPS"
                    f"  {stats['state']}{ready}  预计剩余 {time_label(remaining)}")
        disk = shutil.disk_usage(self.work).free
        lines = [bar("判重", detected, total), bar("超分", inferred, found, not done),
                 bar("编码", packets, total),
                 f"复用率 {(exact + near) / max(detected, 1):.2%} · 精确 {exact} · 近似 {near} "
                 f"· 待超分 {found - inferred}",
                 f"Drive 判重已保存 {detection_saved}/{total} · 视频已提交 {committed}/{total} "
                 f"· {'提交中' if uploading else '等待提交'} "
                 f"· 积压 {backlog / 1024**2:.1f} MiB",
                 f"本地缓存 {cached / 1024**3:.2f} GiB · 剩余 {disk / 1024**3:.2f} GiB "
                 f"· 已运行 {time_label(elapsed)}"]
        media.report_encoding_progress("\n".join(lines))

    def monitor(self, backend):
        next_sample = self.started
        while not self.finished.is_set() and self.failure is None:
            if time.monotonic() >= next_sample:
                self.sample_resources(backend)
                next_sample = time.monotonic() + 5
            self.report()
            self.finished.wait(1)


def process(path, source, encoding, reuse, backend, work, journal, interval, on_commit,
            *, append=False, reserve=0, persist_complete=True, metrics=None):
    spool = Pipeline(source, work, journal, reserve, persist_complete)
    saved = spool.saved
    step = Fraction(media.track_timescale(source.fps), 1) / source.fps
    if not 0 <= spool.start <= source.frames or saved["dts"] != spool.start * step:
        raise MediaError("恢复帧号或 DTS 与源视频时间轴不兼容")
    if spool.start == source.frames:
        return None
    spool.recovered = journal.restore_detection(spool.start, source.frames, saved["rep"])
    spool.detection_restored = spool.detection_saved = spool.start + len(spool.recovered)
    spool.totals.update(action for _, action, _ in spool.recovered)
    if spool.recovered:
        LOG.info("已恢复判重映射至 %s/%s 帧，视频从 %s 帧接续",
                 spool.detection_restored, source.frames, spool.start)
    processes = Processes(work)
    assert step.denominator == 1
    workers = []

    def worker(stage, action, *args):
        def guarded():
            try:
                action(*args)
            except Stopped:
                pass
            except BaseException as exc:
                exc.stage = stage
                if spool.cancel(exc):
                    processes.stop()
            finally:
                if stage in spool.activity:
                    spool.activity[stage].finish()

        thread = threading.Thread(target=guarded, name=stage)
        thread.start()
        workers.append(thread)
        return thread

    def checked_read(name, stream):
        try:
            yield from stream
        except (MediaError, OSError):
            processes.check(name)
            raise

    def read_at(name, index):
        with source_reader(processes, name, path, source, index, 1) as reader:
            frame, = checked_read(name, (media.read_frame(reader, spool.input_size) for _ in range(1)))
        processes.check(name)
        return frame

    def detect():
        start, ref = spool.start, saved["rep"]
        anchor = read_at("anchor", ref) if ref is not None and reuse.mode != "off" else None
        previous = None
        if start and reuse.mode == "conservative" and hasattr(reuse, "global_mae_threshold"):
            previous = anchor if ref == start - 1 else read_at("previous", start - 1)
        history = saved["history"]
        if history is None:
            action, exact_run = saved["legacy_history"]
            if hasattr(reuse, "global_mae_threshold"):
                history = 1
            else:
                lookahead = reuse.anchors if reuse.mode == "conservative" else 0
                history = (min(exact_run + (action == "infer"), lookahead) if exact_run
                           else int(action == "infer"))
        def publish(index, rep, action, history, frame, *, replay=False):
            with spool.changed:
                if spool.failure is not None:
                    raise Stopped
            if action == "infer":
                spool.request(rep, frame)
            elif index == start:
                # The first pending frame can reference a representative before the video boundary.
                spool.request(rep, anchor)
            with spool.changed:
                spool.mapping.append((rep, action, history))
                spool.detected += 1
                if not replay:
                    spool.totals[action] += 1
                spool.changed.notify_all()

        until = source.frames
        if spool.detection_restored == source.frames:
            until = max((rep + 1 for rep, action, _ in spool.recovered if action == "infer"),
                        default=start)
        count = until - start
        stream = (source_reader(processes, "source", path, source, start,
                                count if until < source.frames else None)
                  if count else nullcontext())
        with stream as reader:
            frames = checked_read("source", (media.read_frame(reader, spool.input_size)
                                            for _ in range(start, until)))
            for index, (rep, action, history) in enumerate(spool.recovered, start):
                frame = next(frames) if index < until else None
                publish(index, rep, action, history, frame, replay=True)
                if action == "infer":
                    anchor = frame
                ref, previous = rep, frame
            spool.recovered.clear()
            if spool.detection_restored < source.frames:
                for index, rep, action, history, frame in classify_from(
                        frames, source, reuse, spool.detection_restored, ref, anchor, previous, history):
                    publish(index, rep, action, history, frame)
            if reader is not None and reader.read(1):
                raise MediaError("恢复后的源解码帧超过预期")
        if count:
            processes.check("source")
        with spool.changed:
            spool.detect_done = True
            spool.changed.notify_all()
        spool.urgent.set()

    def feed(writer):
        try:
            with writer:
                position = 0
                while (ref := spool.representative(position, "推理供帧")) is not None:
                    cached = spool.raw(ref)
                    with cached.open("rb") as reader:
                        copy_bytes(reader, writer, spool.input_size)
                    with spool.changed:
                        spool.remove(cached, spool.input_size)
                    position += 1
            processes.check("representatives")
        except (BrokenPipeError, MediaError):
            # The input muxer may see a broken pipe before the Video2X failure is reported.
            inference, _ = processes.children["inference"]
            try:
                inference.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            else:
                check_inference(processes, backend, source.scale, decoder=False)
            raise

    def infer():
        if spool.representative(0, "超分") is None:
            return
        writer, reader = start_inference(processes, backend, source, work)
        feeder = worker("推理供帧", feed, writer)
        with reader:
            position = 0
            while (ref := spool.representative(position, "超分")) is not None:
                with spool.allocate(spool.raw(ref, upscaled=True), spool.output_size,
                                    "超分", spool.fragment_room) as target:
                    try:
                        copy_bytes(reader, target, spool.output_size)
                    except MediaError:
                        check_inference(processes, backend, source.scale)
                        raise
                with spool.changed:
                    spool.outputs.add(ref)
                    spool.inferred += 1
                    spool.changed.notify_all()
                position += 1
            if reader.read(1):
                raise MediaError("Video2X 返回了额外的代表帧")
        check_inference(processes, backend, source.scale)
        feeder.join()

    def encode():
        encoder = processes.start("encode", [
            *media.FFMPEG, "-filter_threads", "1", "-stats_period", "1",
            "-progress", work / "encoder.progress",
            *media.encoder_arguments(source, source.scale, encoding),
            "-use_editlist", "0", "-movflags", "+empty_moov+default_base_moof+frag_keyframe+skip_trailer",
            "-f", "mp4", "pipe:1",
        ], priority=5 if encoding.codec == "libx264" else 2,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        def collect():
            try:
                spool.collect(encoder.stdout, int(step))
            except MediaError as exc:
                if encoder.poll() is not None:
                    processes.check("encode")
                raise exc

        collector = worker("碎片收集", collect)
        ref, frame = None, None
        try:
            with encoder.stdin:
                for position in range(source.frames - spool.start):
                    with spool.changed:
                        spool.wait(lambda: position < len(spool.mapping), "编码", "等待判重映射")
                        next_ref, _, _ = spool.mapping[position]
                        if next_ref != ref:
                            spool.wait(lambda: next_ref in spool.outputs, "编码", "等待超分结果")
                        spool.encoder_position = position + 1
                    if next_ref != ref:
                        ref = next_ref
                        cached = spool.raw(ref, upscaled=True)
                        frame = cached.read_bytes()
                        if len(frame) != spool.output_size:
                            raise MediaError(f"超分缓存帧 {ref} 大小不符")
                        with spool.changed:
                            # Future references can only use this held frame or a newer one.
                            spool.outputs.remove(ref)
                            spool.remove(cached, spool.output_size)
                    encoder.stdin.write(frame)
        except OSError:
            processes.check("encode")
            raise
        collector.join()
        processes.check("encode")
        if spool.encoded != source.frames:
            raise MediaError(f"实际编码 {spool.encoded}/{source.frames} 帧")

    try:
        worker("进度显示", spool.monitor, backend)
        worker("Drive 提交", spool.upload, interval, append, on_commit, processes)
        stages = [worker("判重", detect), worker("超分", infer), worker("编码", encode)]
        for stage in stages:
            stage.join()
    except BaseException as exc:
        exc.stage = "流水线"
        if spool.cancel(exc):
            processes.stop()
    finally:
        spool.finished.set()
        spool.urgent.set()
        # The inference feeder and fMP4 reader may have been started by a stage.
        for thread in workers:
            thread.join()
        processes.close()
    if metrics is not None:
        metrics.update(spool.metrics())
    if spool.failure is not None:
        spool.failure.committed = spool.committed
        spool.failure.detection_saved = spool.detection_saved
        spool.failure.total_frames = source.frames
        raise spool.failure
    spool.report()
    journal.runtime_init = spool.init
    journal.local_tail = [path for path, *_ in spool.fragments]
