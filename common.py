from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager

import config

LOG = logging.getLogger("video2x.colab")


class MediaError(RuntimeError):
    """单个输入、检查点或媒体输出无法安全处理。"""


class EnvironmentError(RuntimeError):
    """GPU、模型或关键依赖出现全局错误。"""


@contextmanager
def phase(name):
    start = time.monotonic()
    LOG.info("%s 开始", name)
    try:
        yield
    except BaseException as exc:
        if not hasattr(exc, "stage"):
            exc.stage = name
        LOG.exception("%s 失败 %.3fs", name, time.monotonic() - start)
        raise
    else:
        LOG.info("%s 完成 %.3fs", name, time.monotonic() - start)


def command(args, *, error=MediaError, **kwargs):
    args = list(map(str, args))
    LOG.debug("%s", shlex.join(args))
    try:
        result = subprocess.run(args, capture_output=True, check=False, **kwargs)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EnvironmentError(f"命令启动或执行失败：{args[0]}：{exc}") from exc
    if result.returncode or (args[0] in {config.FFMPEG_COMMAND, config.FFPROBE_COMMAND}
                             and result.stderr):
        message = (result.stdout + result.stderr).decode("utf-8", "replace")
        LOG.error("%s (exit=%s)\n%s", shlex.join(args), result.returncode, message)
        failure = error(message.strip()[-6000:] or f"命令失败：{args[0]}")
        failure.exit_code = result.returncode
        raise failure
    return result.stdout


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def identity(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def sha256(path):
    with phase(f"SHA-256 {path.name}"), path.open("rb") as file:
        digest = hashlib.sha256()
        while chunk := file.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_record(path, data):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as file:
            file.write(canonical(data))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        if load_record(path) != data:
            raise MediaError(f"状态回读失败：{path}")
    finally:
        temp.unlink(missing_ok=True)


def load_record(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def fingerprint(path):
    return {"size": path.stat().st_size, "sha256": sha256(path)}


def copy_synced(source, target):
    with phase(f"文件传输 {source.name} → {target.name}"):
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())


def copy_checked(source, target, expected):
    copy_synced(source, target)
    if fingerprint(target) != expected:
        raise MediaError(f"写入后文件校验失败：{target}")


def copy_fingerprinted(source, target, *, sync=False, progress=None, on_sync=None):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as src, target.open("xb") as dst:
        while chunk := src.read(4 * 1024**2):
            dst.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if progress is not None:
                progress(size)
        if sync:
            if on_sync is not None:
                on_sync()
            dst.flush()
            os.fsync(dst.fileno())
    return {"size": size, "sha256": digest.hexdigest()}


def free_space(path, required, reserve=0, reported=None):
    free = shutil.disk_usage(path).free
    if reported is not None:
        free = min(free, reported) if free else reported
    if free < required + reserve:
        raise MediaError(f"{path} 空间不足：当前 {free:,} B，需要 {required + reserve:,} B")
    LOG.info("空间检查 %s，可用 %s B，本步估算 %s B", path, free, required + reserve)
