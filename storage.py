from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import media
from common import (LOG, MediaError, atomic_record, canonical, copy_checked, copy_fingerprinted, copy_synced, fingerprint,
                     free_space, identity, load_record, phase)
from drive_verify import FINAL_CONFIRM_TIMEOUT, MY_DRIVE, RemoteDrive
from reuse import validate_mapping


@dataclass(frozen=True)
class Publication:
    path: Path
    receipt: Path
    record: dict

    def mark_verified(self):
        if self.record["status"] != "verified":
            atomic_record(self.receipt, self.record | {"status": "verified"})


class DriveSpace:
    def __init__(self, path, reported, reserve, *, drive_mount, final_confirm_timeout=FINAL_CONFIRM_TIMEOUT):
        self.path = path
        self.remaining = reported
        self.reserve = reserve
        self.drive_mount = drive_mount
        self.final_confirm_timeout = final_confirm_timeout
        self.remote = RemoteDrive() if drive_mount and path.resolve().is_relative_to(MY_DRIVE) else None

    def check(self, required):
        if self.drive_mount and self.remaining is None:
            mounted = shutil.disk_usage(self.path).free
            raise MediaError(f"Drive 真正配额未知（挂载层报告 {mounted:,} B）。"
                             "请在 Notebook 填入从 Google Drive 查得的可用 GiB")
        if self.remote is not None and self.remaining is not None and self.remaining < required + self.reserve:
            available = self.remote.available()
            if available is not None:
                self.remaining = available
        free_space(self.path, required, self.reserve, self.remaining)

    def debit(self, size):
        if self.remaining is not None:
            self.remaining -= size

    def verify(self, path, props, *, recovering=False, **options):
        if self.remote is not None:
            return self.remote.verify(path, props, resumable=recovering, **options)
        return fingerprint(path) == {"size": props["size"], "sha256": props["sha256"]}

    def confirm_record(self, path, record, *, remote=None, cancel=None):
        remote = self.remote if remote is None else remote
        if remote is not None and not remote.verify(
                path, {"size": len(canonical(record)), "sha256": identity(record)}, cancel=cancel):
            raise MediaError(f"Drive 未确认状态记录：{path.name}")


@contextmanager
def writer_lock(runtime, root):
    # Colab 是 Linux。锁限定为同一运行时，Drive 根目录由一个运行时独占使用。
    import fcntl

    path = runtime / f"writer-{identity(str(root.resolve()))}.lock"
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MediaError(f"当前运行时已有进程使用此 Drive 根目录：{root}") from exc
        yield


def stored_copy(source, target, info, space):
    space.check(info["size"])
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
    try:
        copy_synced(source, temp)
        os.replace(temp, target)
        if not space.verify(target, info):
            raise MediaError(f"Drive 目标文件未通过回读：{target}")
        space.debit(info["size"])
    finally:
        temp.unlink(missing_ok=True)


def checkpoint_room(work, required, reserve=0):
    if shutil.disk_usage(work).free < required + reserve:
        # 这些本地文件已有通过 SHA-256 回读的 Drive 副本。
        for path in sorted(work.glob("segment-*.mp4")):
            path.unlink()
            if shutil.disk_usage(work).free >= required + reserve:
                break
    free_space(work, required, reserve)


class Checkpoints:
    def __init__(self, root, spec, space, *, create=True):
        self.spec = spec
        self.task = identity(spec)
        self.directory = root / self.task
        self.space = space
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)
            meta = self.directory / "task.json"
            if load_record(meta) != {"task": self.task, "spec": spec}:
                atomic_record(meta, {"task": self.task, "spec": spec})

    def compatible_legacy(self):
        for folder in sorted(self.directory.parent.iterdir()):
            if folder == self.directory or not TASK_RE.fullmatch(folder.name):
                continue
            manifest = load_record(folder / "task.json") or {}
            spec = manifest.get("spec")
            if (not isinstance(spec, dict) or not isinstance(spec.get("backend"), dict)
                    or manifest.get("task") != folder.name):
                continue
            backend = spec["backend"].copy()
            trace = {key: backend.pop(key) for key in ("gpu_profile", "ffmpeg", "ffprobe")
                     if key in backend}
            if trace and (spec | {"backend": backend}) == self.spec and identity(spec) == folder.name:
                yield Checkpoints(folder.parent, spec, self.space), trace

    def paths(self, segment):
        base = self.directory / f"segment-{segment.number:06d}"
        return base.with_suffix(".mp4"), base.with_suffix(".json")

    def restore(self, segment, local, source):
        path, meta = self.paths(segment)
        record = load_record(meta)
        if record is None or not path.is_file():
            return None
        props = record.get("file")
        if not isinstance(props, dict) or type(props.get("size")) is not int or props["size"] <= 0:
            LOG.warning("检查点 %s 的文件大小记录无效", path)
            return None
        checkpoint_room(local.parent, props["size"])
        try:
            if (record["task"], record["number"], record["start"], record["stop"],
                record["expected_frames"], record["validation"]) != (
                    self.task, segment.number, segment.start, segment.stop, segment.count, "verified"):
                raise MediaError("分段身份或帧边界不匹配")
            if not validate_mapping(record["mapping"], segment.count, self.spec["reuse"]["mode"]):
                raise MediaError("分段映射损坏")
            if identity(record["mapping"]) != record["mapping_sha256"]:
                raise MediaError("分段映射摘要损坏")
            if not media.valid_evidence(record["media"], source, self.spec["scale"],
                                        segment.count, segment=True):
                raise MediaError("分段媒体属性与记录不匹配")
            # 记录在完整媒体验证后提交，校验下载副本是否仍是同一文件。
            copy_checked(path, local, props)
        except (MediaError, OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            LOG.warning("检查点 %s 需重做：%s", path, exc)
            local.unlink(missing_ok=True)
            return None
        LOG.info("已恢复分段 %s [%s,%s)，处理环境：%s", segment.number, segment.start,
                 segment.stop, record.get("runtime", {}))
        return record

    def commit(self, segment, local, source, mapping, stats, started, runtime):
        with phase(f"分段提交 {segment.number} [{segment.start},{segment.stop})"):
            if not validate_mapping(mapping, segment.count, self.spec["reuse"]["mode"]):
                raise MediaError("待提交分段的原始帧映射不完整")
            _, evidence, _ = media.validate_video(
                local, source, self.spec["scale"], segment.count, segment=True)
            path, meta = self.paths(segment)
            props = fingerprint(local)
            stored_copy(local, path, props, self.space)
            stats = stats | {"processing_s": stats["total_s"], "total_s": time.monotonic() - started}
            record = {"task": self.task, "number": segment.number, "start": segment.start,
                      "stop": segment.stop, "expected_frames": segment.count,
                      "file": props, "validation": "verified", "media": evidence,
                      "mapping": mapping, "mapping_sha256": identity(mapping),
                      "stats": stats, "preencode_sha256": None, "runtime": runtime}
            atomic_record(meta, record)
            LOG.info("分段 %s 处理环境：%s", segment.number, runtime)
            return record

    def adopt(self, segment, local, record, runtime):
        path, meta = self.paths(segment)
        stored_copy(local, path, record["file"], self.space)
        record = record | {"migrated_from": record["task"], "task": self.task, "runtime": runtime}
        atomic_record(meta, record)
        return record

    def receipt_path(self, output_folder, output_name):
        key = identity([output_folder.name, output_name])
        return self.directory / f"publication-{key}.json"

    def completion_log(self, receipt):
        return self.directory.parent.parent / "logs" / f"completed-{self.task}-{receipt.name}"

    def verify_final(self, path, props, *, recovering=False, remote=None, cancel=None):
        def progress(elapsed, timeout, reason):
            message = f"等待云端确认 {path.name} · {int(elapsed)} 秒 / {timeout:g} 秒 · {reason}"
            if remote is None:
                media.report_encoding_progress(message)
            else:
                LOG.info("%s", message)

        with phase("Drive 服务器确认成片"):
            options = {"timeout": self.space.final_confirm_timeout, "progress": progress, "publication": True}
            if remote is not None:
                return remote.verify(path, props, cancel=cancel, **options)
            return self.space.verify(path, props, recovering=recovering,
                                     **options)

    def final_existing(self, output_folder, stem, suffix, source, *, defer=False):
        continuous = self.spec["schema"] == 2
        receipts = sorted(self.directory.glob("publication-*.json"))
        logs = self.directory.parent.parent / "logs"
        receipts += sorted(logs.glob(f"completed-{self.task}-publication-*.json"))
        for meta in receipts:
            record = load_record(meta) or {}
            name = record.get("name", "")
            if (record.get("task") != self.task or record.get("requested") != stem + suffix
                    or not isinstance(name, str) or name in {"", ".", ".."}
                    or "/" in name or "\\" in name or not name.endswith(suffix)
                    or record.get("status") not in ("ready", "verified")
                    or (meta.parent == logs and record["status"] != "verified")
                    or meta not in {self.receipt_path(output_folder, name),
                                    self.completion_log(self.receipt_path(output_folder, name))}):
                continue
            path = output_folder / name
            if not (defer and self.space.remote is not None and record.get("mounted") is True) and not path.is_file():
                continue
            try:
                if not continuous or "media" in record:
                    if not media.valid_evidence(record["media"], source, self.spec["scale"], source.frames):
                        raise MediaError("最终输出媒体属性不匹配")
                props = record["file"]
                if (type(props["size"]) is not int or props["size"] <= 0
                        or not re.fullmatch(r"[a-f0-9]{64}", props["sha256"])):
                    raise MediaError("成片发布记录缺少有效的文件大小或 SHA-256")
            except (MediaError, TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
                LOG.warning("保留无法验证的已有文件 %s：%s", path, exc)
                continue
            if defer:
                return Publication(path, meta, record)
            if record["status"] == "ready" and (continuous or self.space.remote is not None):
                # Retry the same publication, including after a timeout in a previous runtime.
                if not self.verify_final(path, props):
                    raise MediaError("待确认成片的文件大小或 SHA-256 不匹配")
            else:
                try:
                    verified = self.verify_final(path, props, recovering=True)
                    if not verified:
                        raise MediaError("最终输出 SHA-256 或文件大小不匹配")
                except (MediaError, OSError) as exc:
                    LOG.warning("保留无法验证的已有文件 %s：%s", path, exc)
                    continue
            if record["status"] != "verified":
                record = record | {"status": "verified"}
                atomic_record(meta, record)
            return Publication(path, meta, record)
        return None

    def publish(self, target, output_folder, stem, suffix, evidence, hook, *, defer=False):
        with phase("写入并发布成片"):
            continuous = self.spec["schema"] == 2
            size = target.stat().st_size
            if continuous and not size:
                raise MediaError("封装产物为空，保留原始视频与检查点")
            scale_suffix = f"_x{self.spec['scale']}"
            base = stem.removesuffix(scale_suffix)
            version = 0
            while True:
                tag = "" if version == 0 else f"_{self.task[:12]}"
                if version > 1:
                    tag += f"_{version}"
                path = output_folder / f"{base}{tag}{scale_suffix}{suffix}"
                if not path.exists():
                    break
                version += 1
            meta = self.receipt_path(output_folder, path.name)
            stage = output_folder / f".video2x-{self.task}-{uuid.uuid4().hex}.upload"
            self.space.check(size)
            try:
                if continuous or self.space.remote is not None:
                    last_report = 0

                    def report_copy(written):
                        nonlocal last_report
                        now = time.monotonic()
                        if written in {0, size} or now - last_report >= 1:
                            media.report_encoding_progress(
                                f"写入 Drive 挂载目录  {media.progress_bar(written, size)}  "
                                f"{written:,}/{size:,} B · 同步计算 SHA-256")
                            last_report = now

                    report_copy(0)
                    props = copy_fingerprinted(
                        target, stage, sync=True, progress=report_copy,
                        on_sync=lambda: media.report_encoding_progress("正在同步挂载写入"))
                else:
                    props = fingerprint(target)
                    copy_synced(target, stage)
                record = {"task": self.task, "name": path.name, "requested": stem + suffix,
                          "file": props, "status": "ready"}
                if not continuous:
                    record["media"] = evidence
                atomic_record(meta, record)
                hook("before_publish")
                if path.exists():
                    raise MediaError(f"发布时发现目标文件冲突：{path}")
                if continuous:
                    media.report_encoding_progress("正在发布正式文件名")
                os.replace(stage, path)
                self.space.debit(props["size"])
                hook("after_publish_rename")
                if self.space.remote is not None:
                    if not path.is_file() or path.stat().st_size != props["size"]:
                        raise MediaError(f"挂载目录中的成片缺失或大小不匹配：{path.name}")
                    record["mounted"] = True
                    atomic_record(meta, record)
                    media.report_encoding_progress(f"挂载写入完成 · {path.name} · {props['size']:,} B")
                publication = Publication(path, meta, record)
                if defer:
                    return publication
                verified = self.verify_final(path, props)
                if not verified:
                    raise MediaError("已发布成片未通过 Drive 回读检验")
                publication.mark_verified()
            finally:
                stage.unlink(missing_ok=True)
            return path


TASK_RE = re.compile(r"[a-f0-9]{64}\Z")
