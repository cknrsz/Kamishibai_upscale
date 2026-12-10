from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
import tempfile
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import continuous, media
from backend import Inference, Video2X
from batch import Batch, Settings, clean_checkpoints
from common import EnvironmentError, MediaError, phase
from drive_verify import MY_DRIVE
from journal import Journal
from reuse import Reuse
from storage import TASK_RE, DriveSpace, writer_lock


def check_gpu(backend, runtime):
    with phase("GPU 简短推理"), tempfile.TemporaryDirectory(prefix="video2x-check-", dir=runtime) as name:
        work = Path(name)
        path = work / "check.nut"
        size = (96, 64)
        count = 2
        fps = media.Fraction(24)
        pixels = size[0] * size[1]
        frame = bytes([16]) * pixels + bytes([128]) * (pixels // 2)
        with media.lossless_writer(path, size, fps) as writer:
            for _ in range(count):
                writer.write(frame)
        continuous.isolated_inference(path, SimpleNamespace(size=size, fps=fps, scale=2, frames=count),
                                      backend, work)


def positive_encoder_threads(value):
    threads = int(value)
    if threads < 1:
        raise argparse.ArgumentTypeError("编码线程数须为正整数")
    return threads


def arguments():
    parser = argparse.ArgumentParser(description="Colab Video2X Real-CUGAN")
    parser.add_argument("action", choices=("check", "batch", "clean", "preview", "drive-probe"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=Path("/content/video2x-runtime"))
    parser.add_argument("--segment-seconds", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-interval", type=float,
                        default=Settings().checkpoint_interval, help="Drive 检查点提交周期（秒）")
    parser.add_argument("--final-confirm-timeout", type=float,
                        default=Settings().final_confirm_timeout, help="单个成片的 Drive 云端验证期限（秒）")
    parser.add_argument("--reuse", choices=("off", "exact", "conservative"), default="off")
    parser.add_argument("--drive-free-gib", type=float)
    parser.add_argument("--reserve-gib", type=float, default=1)
    parser.add_argument("--stop-on-input-error", action="store_true")
    parser.add_argument("--model", default=Inference().model)
    parser.add_argument("--noise", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--syncgap", type=int, default=3)
    parser.add_argument("--device", type=int)
    parser.add_argument("--encoder", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--encoder-threads", type=positive_encoder_threads,
                        help="libx264 线程数，默认使用进程可用逻辑核心数减 2（至少 1）")
    parser.add_argument("--crf", type=int, default=media.Encoding().crf)
    parser.add_argument("--cq", type=int, default=media.Encoding().cq)
    parser.add_argument("--preset", help="编码器预设，默认 slow")
    parser.add_argument("--task")
    parser.add_argument("--preview-output", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--accept-experimental-conservative", action="store_true")
    return parser.parse_args()


def main():
    args = arguments()
    numeric = [args.checkpoint_interval, args.final_confirm_timeout, args.reserve_gib]
    if args.segment_seconds is not None:
        numeric.append(args.segment_seconds)
    if args.drive_free_gib is not None:
        numeric.append(args.drive_free_gib)
    if not all(map(math.isfinite, numeric)):
        raise MediaError("提交周期、云端验证期限和存储空间须为有限数值")
    runtime = args.runtime.resolve()
    root = args.root.resolve()
    if runtime.is_relative_to(MY_DRIVE.parent) or runtime == root:
        raise MediaError("运行时目录须位于 Colab 本地磁盘")
    # 避免 Drive 未挂载时误向 /content 同名目录写入。
    if Path("/content/drive") in root.parents and not Path("/content/drive/MyDrive").is_dir():
        raise EnvironmentError("请先挂载 Google Drive")
    runtime.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if args.action == "preview":
        if not TASK_RE.fullmatch(args.task or ""):
            raise MediaError("预览需要完整的 64 位任务 ID")
        journal = Journal(root / "checkpoints" / args.task, DriveSpace(root, None, 0, drive_mount=True))
        journal.restore()
        path = args.preview_output or runtime / f"preview-{args.task}.mp4"
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            journal.materialize(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        print(path, flush=True)
        return 0
    log_name = f"{args.action}-{datetime.now(timezone.utc):%Y%m%d-%H%M%SZ}-{uuid.uuid4().hex[:8]}.log"
    local_log = runtime / log_name
    handler = logging.FileHandler(local_log, encoding="utf-8")
    try:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                            handlers=[logging.StreamHandler(), handler], force=True)
        return execute(args, root, runtime)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        try:
            shutil.copyfile(local_log, logs / log_name)
            local_log.unlink()
        except OSError:
            logging.getLogger(__name__).warning("日志保存在本地 %s", local_log)


def execute(args, root, runtime):
    with writer_lock(runtime, root):
        if args.action == "drive-probe":
            from drive_probe import measure

            measure(root, runtime)
            return 0
        if args.action == "clean":
            files = clean_checkpoints(root, args.task or "", apply=args.apply)
            for path in files:
                print(path)
            return 0
        if args.action == "batch" and args.reuse == "conservative" and not args.accept_experimental_conservative:
            raise MediaError("保守模式仍待真实 MMD 观感验收。明确启用实验模式后方可批跑")
        defaults = media.Encoding()
        encoder = replace(defaults, crf=args.crf, cq=args.cq, threads=args.encoder_threads,
                          codec="h264_nvenc" if args.encoder == "gpu" else defaults.codec,
                          preset=args.preset or ("slow" if args.encoder == "gpu" else defaults.preset))
        settings = Settings(segment_seconds=args.segment_seconds, reserve_bytes=int(args.reserve_gib * 1024**3),
                            drive_free_bytes=None if args.drive_free_gib is None
                            else int(args.drive_free_gib * 1024**3),
                            continue_on_media_error=not args.stop_on_input_error,
                            encoding=encoder, reuse=Reuse(args.reuse),
                            checkpoint_interval=args.checkpoint_interval,
                            final_confirm_timeout=args.final_confirm_timeout)
        if (settings.checkpoint_interval <= 0 or settings.final_confirm_timeout <= 0 or settings.reserve_bytes < 0
                or settings.segment_seconds is not None and settings.segment_seconds <= 0):
            raise MediaError("提交周期和云端验证期限须大于零，空间预留须为非负数")
        if args.action == "batch":
            if settings.drive_free_bytes is None or settings.drive_free_bytes <= 0:
                raise MediaError("批处理前请填写 Google Drive 实际可用空间（GiB）")
            space = DriveSpace(root, settings.drive_free_bytes, settings.reserve_bytes, drive_mount=True)
            if space.remote is not None and space.remote.folder(root) is None:
                raise EnvironmentError("Drive API 无法确认项目目录，请核对只读授权及所用账户")
        encoder.check_available()
        (root / "weights").mkdir(exist_ok=True)
        backend = Video2X(runtime / "video2x-6.4.0", runtime, root / "weights",
                          Inference(args.model, args.noise, args.threads, args.syncgap), args.device,
                          scales=(2,) if args.action == "check" else (2, 4))
        if args.action == "check":
            check_gpu(backend, runtime)
        if args.action == "batch":
            return Batch(root, runtime, settings, backend).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
