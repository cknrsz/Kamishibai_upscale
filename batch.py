from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, local

import config
import continuous, media
from common import (LOG, EnvironmentError, MediaError, atomic_record, copy_checked, copy_fingerprinted,
                     fingerprint, free_space, identity, load_record, phase)
from drive_verify import FINAL_CONFIRM_TIMEOUT, RemoteDrive
from processing import process_segment
from journal import Journal
from media import output_paths, scan_directory
from reuse import Reuse
from storage import TASK_RE, Checkpoints, DriveSpace, Publication, checkpoint_room


@dataclass(frozen=True)
class Settings:
    segment_seconds: float | None = None  # Only for explicit legacy callers and comparison tools.
    reserve_bytes: int = 1024**3
    drive_free_bytes: int | None = None
    continue_on_media_error: bool = True
    delete_source: bool = True
    encoding: media.Encoding = media.Encoding()
    reuse: Reuse = Reuse()
    checkpoint_interval: float = getattr(config, "COLAB_CHECKPOINT_INTERVAL_SECONDS", 10)
    final_confirm_timeout: float = FINAL_CONFIRM_TIMEOUT


def task_spec(source_hash, source, plan, suffix, settings, backend):
    backend_spec = backend.signature(source.scale)
    inference = backend_spec.get("inference")
    if isinstance(inference, dict) and "threads" in inference:
        backend_spec = backend_spec | {
            "inference": {key: value for key, value in inference.items() if key != "threads"},
        }
    encoding = settings.encoding.parameters(source.fps)
    if plan is None and settings.encoding.codec == "libx264":
        # Preserve schema 2 checkpoint IDs. The fMP4 init check still gates appending.
        encoding["threads"] = 2
    return {
        "schema": 2 if plan is None else 1,
        "source_sha256": source_hash,
        "source_format": {"size": list(source.size), "fps": str(source.fps),
                          "format": source.stream["pix_fmt"], "colors": source.colors,
                          "sar": source.stream.get("sample_aspect_ratio")},
        "scale": source.scale,
        "segment_seconds": settings.segment_seconds,
        "plan": None if plan is None else [asdict(item) for item in plan],
        "encoding": encoding | {
            "target_container": suffix.lower(), "segment_container": "fmp4" if plan is None else "mp4",
            "mux": "copy-original-streams-and-chapters-v1", "video_metadata": "source-sar-and-sdr-vui",
        },
        "backend": backend_spec,
        "reuse": asdict(settings.reuse) | {
            "algorithm": "anchor-sparse-luma-v1", "preprocessing": "native-yuv420p-active-bytes",
            "representative": "first-kept-in-adjacent-run", "segment_independent": plan is not None,
        },
    }


def summarize(stats):
    keys = ("frames", "inferences", "exact", "approximate", "decode_s", "detect_s",
            "infer_s", "cache_s", "encode_s", "total_s")
    total = {key: sum(item[key] for item in stats) for key in keys}
    total["reuse_rate"] = 1 - total["inferences"] / total["frames"]
    return total


def noop(_event):
    pass


class Batch:
    def __init__(self, root, runtime, settings, backend, *, drive_mount=True, hook=noop):
        self.root = root
        self.runtime = runtime
        self.settings = settings
        self.backend = backend
        self.hook = hook
        for directory in ("input", "output", "weights", "checkpoints", "logs"):
            (root / directory).mkdir(parents=True, exist_ok=True)
        self.space = DriveSpace(root, settings.drive_free_bytes, settings.reserve_bytes,
                                drive_mount=drive_mount, final_confirm_timeout=settings.final_confirm_timeout)
        self.publication_workers = None
        self.publication_clients = local()
        self.publication_cancel = Event()
        self.pending_publications = {}
        self.publications_by_source = {}
        self.publication_results = []
        self.publication_history = None

    def run(self):
        if self.space.remote is not None:
            self.publication_cancel.clear()
            self.publication_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="drive-publication")
        try:
            return self.run_inputs()
        finally:
            if self.publication_workers is not None:
                self.publication_cancel.set()
                self.publication_workers.shutdown(cancel_futures=True)
                self.publication_workers = None
            self.pending_publications.clear()
            self.publications_by_source.clear()
            self.publication_results.clear()
            self.publication_history = None

    def run_inputs(self):
        failed = 0
        originals = scan_directory(self.root / "input")
        if originals and (self.settings.delete_source or self.publication_workers is not None):
            self.publication_history = self.read_publication_history()
        if self.publication_workers is not None:
            output = self.root / "output"
            requested = {name.casefold() for name, entries in (self.publication_history or {}).items()
                         if any(record.get("status") == "ready" for _, record in entries)}
            originals.sort(key=lambda path: not any(output_paths(path, output, scale)[0].name.casefold() in requested
                                                     for scale in (2, 4)))
        for original in originals:
            try:
                status, path, _ = self.run_one(original)
                if status != "等待云端确认":
                    print(f"[{status}] {path.name}", flush=True)
            except EnvironmentError as exc:
                self.report_failure(original, exc)
                LOG.exception("全局环境失败，批处理停止")
                raise
            except Exception as exc:
                failed += 1
                self.report_failure(original, exc)
                LOG.exception("单个视频处理失败：%s", original.name)
                if not self.settings.continue_on_media_error:
                    break
        failed += self.finish_publications()
        return int(failed > 0)

    def queue_publication(self, original, source_props, check, publication, *, existing=False):
        media.report_encoding_progress(f"等待云端确认 · {publication.path.name}")
        print(f"[等待云端确认] {publication.path.name}", flush=True)
        key = check.receipt_path(publication.path.parent, publication.path.name)
        previous_publication, previous = self.pending_publications.get(key, (None, None))
        if previous_publication is not publication:
            previous = None
        future = self.publication_workers.submit(self.finish_publication, original, source_props,
                                                 check, publication, existing, previous)
        self.pending_publications[key] = publication, future
        self.publications_by_source[source_props["sha256"]] = future
        self.publication_results.append(future)
        return "等待云端确认", publication.path, check.task

    def publication_remote(self):
        if not hasattr(self.publication_clients, "remote"):
            self.publication_clients.remote = RemoteDrive()
        return self.publication_clients.remote

    def verify_publication(self, check, publication):
        return check.verify_final(publication.path, publication.record["file"],
                                  remote=self.publication_remote(), cancel=self.publication_cancel)

    def confirm_and_clean(self, original, source_props, check, publication, verify, *,
                          previous=None, background=False):
        verified = False
        try:
            if previous is None:
                if not verify():
                    raise MediaError("成片未通过云端核验")
                publication.mark_verified()
            elif not previous.result()[0]:
                raise MediaError("成片未通过云端核验")
            verified = True
            media.report_encoding_progress(f"云端验证成功 · {publication.path.name}")
            remote = self.publication_remote() if background and self.settings.delete_source else None
            record = publication.record | {"status": "verified"}
            self.clean_completed(original, source_props, None, check, publication.path,
                                 record=record, remote=remote)
        except Exception as exc:
            exc.final_verified = verified
            exc.publication_pending = not verified
            raise

    def finish_publication(self, original, source_props, check, publication, existing, previous):
        try:
            self.confirm_and_clean(original, source_props, check, publication,
                                   lambda: self.verify_publication(check, publication),
                                   previous=previous, background=True)
        except Exception as exc:
            self.report_failure(original, exc)
            LOG.exception("成片确认或清理失败：%s", publication.path.name)
            self.report_publication_result("失败", publication.path)
            return getattr(exc, "final_verified", False), 1
        self.report_publication_result("已验证，跳过" if existing else "完成", publication.path)
        return True, 0

    def finish_publications(self):
        remaining = sum(not future.done() for future in self.publication_results)
        if remaining:
            media.report_encoding_progress(f"正在等待 {remaining} 个成片完成云端核验和清理")
        return sum(future.result()[1] for future in as_completed(self.publication_results))

    def report_publication_result(self, status, path):
        print(f"[{status}] {path.name}", flush=True)

    @staticmethod
    def report_failure(original, error):
        stage = {"判重": "重复帧检测", "超分": "代表帧超分", "推理供帧": "代表帧超分",
                 "编码": "视频编码", "碎片收集": "视频编码"}
        key = getattr(error, "stage", "准备或恢复任务")
        status = getattr(error, "exit_code", None)
        total, committed = getattr(error, "total_frames", None), getattr(error, "committed", None)
        detail = "\n".join(line for line in str(error).strip().splitlines() if line.strip())
        lines = [f"[失败] {original.name}", f"阶段：{stage.get(key, key)}",
                 f"原因：{detail[-800:] or type(error).__name__}"]
        if status is not None:
            lines.append(f"退出码：{status}")
        if total is not None:
            lines.append(f"已安全保存：{committed}/{total} 帧")
            detection_saved = getattr(error, "detection_saved", None)
            if detection_saved is not None:
                lines.append(f"判重结果已保存：{detection_saved}/{total} 帧")
        else:
            lines.append("已安全保存：尚未核对")
        if original.is_file():
            if getattr(error, "final_verified", False):
                lines.append("成片已安全发布，原始视频已保留。重新运行可继续清理。")
            elif getattr(error, "publication_pending", False):
                lines.append("成片发布记录、原始视频和检查点已保留。重新运行会先校验已有成片。")
            else:
                lines.append("原始视频已保留，可重新运行" + ("并恢复已提交进度。" if committed else "。"))
        print("[notebook-failure] " + json.dumps("\n".join(lines), ensure_ascii=False), flush=True)

    def run_one(self, original):
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="video2x-task-", dir=self.runtime) as name:
            return self.process(original, Path(name), started)

    def read_publication_history(self):
        history = {}
        receipts = sorted((self.root / "checkpoints").glob("*/publication-*.json"))
        logs = sorted((self.root / "logs").glob("completed-*-publication-*.json"))
        for path in itertools.chain(receipts, logs):
            record = load_record(path) or {}
            requested = record.get("requested")
            if isinstance(requested, str) and record.get("status") in ("ready", "verified"):
                history.setdefault(requested, []).append((path, record))
        return history

    def historical_publication(self, source, source_hash, preferred, current_task):
        history = self.publication_history
        if history is None:
            history = self.read_publication_history()
        root = self.root / "checkpoints"
        requested_names = dict.fromkeys((preferred.name, preferred.stem + preferred.suffix.lower()))
        seen = {current_task}
        for requested in requested_names:
            for path, record in history.get(requested, ()):
                task = record.get("task")
                if not isinstance(task, str) or not TASK_RE.fullmatch(task) or task in seen:
                    continue
                if path.parent == self.root / "logs":
                    if record["status"] != "verified" or not path.name.startswith(f"completed-{task}-"):
                        continue
                elif path.parent != root / task:
                    continue
                manifest = load_record(root / task / "task.json") or {}
                spec = record.get("spec") if path.parent == self.root / "logs" else None
                if spec is None and manifest.get("task") == task:
                    spec = manifest.get("spec")
                if (not isinstance(spec, dict) or spec.get("source_sha256") != source_hash
                        or spec.get("scale") != source.scale or spec.get("schema") not in (1, 2)):
                    continue
                try:
                    if identity(spec) != task:
                        continue
                except (TypeError, ValueError):
                    continue
                seen.add(task)
                check = Checkpoints(root, spec, self.space, create=False)
                suffix = preferred.suffix.lower() if spec["schema"] == 2 else preferred.suffix
                publication = check.final_existing(preferred.parent, preferred.stem, suffix, source, defer=True)
                if publication is not None:
                    return check, publication
        return None

    def process(self, original, work, started):
        with phase("源文件哈希与媒体探测"):
            local = work / f"source{original.suffix.lower()}"
            if self.settings.segment_seconds is None:
                before = original.stat()
                free_space(work, before.st_size, self.settings.reserve_bytes)
                source_props = copy_fingerprinted(original, local)
                after = original.stat()
                stamp = (after.st_size, after.st_mtime_ns, after.st_ino)
                if (before.st_size, before.st_mtime_ns, before.st_ino) != stamp:
                    raise MediaError("复制期间原始视频已变化")
                source_props["stamp"] = stamp
            else:
                source_props = fingerprint(original)
                free_space(work, source_props["size"], self.settings.reserve_bytes)
                copy_checked(original, local, source_props)
            source = media.inspect_source(local)
            scale = source.scale
            seconds = self.settings.segment_seconds
            plan = None if seconds is None else media.segment_plan(source.frames, source.fps, seconds)
            directory = self.root / "output"
            preferred, _ = output_paths(original, directory, scale)
            out_size = media.output_size(source.size, scale)
            message = (f"{original.name}: {source.size[0]}×{source.size[1]} @ {source.fps} fps，"
                       f"x{scale} → {out_size[0]}×{out_size[1]}，{source.frames} 帧")
            print(message, flush=True)
            LOG.info("%s", message)
            spec = task_spec(source_props["sha256"], source, plan, preferred.suffix,
                             self.settings, self.backend)
        # Identical input bytes can share a task directory even under different filenames.
        pending = self.publications_by_source.get(source_props["sha256"])
        if pending is not None:
            pending.result()
        if self.settings.delete_source:
            historical = self.historical_publication(source, source_props["sha256"], preferred, identity(spec))
            if historical is not None:
                check, publication = historical
                if self.publication_workers is not None:
                    return self.queue_publication(original, source_props, check, publication, existing=True)
                self.confirm_and_clean(original, source_props, check, publication,
                                       lambda: check.verify_final(publication.path, publication.record["file"]))
                return "已验证，跳过", publication.path, check.task
        check = Checkpoints(self.root / "checkpoints", spec, self.space)
        if plan is None:
            return self.process_continuous(original, source_props, local, source, check,
                                           preferred, work, started)
        legacy = list(check.compatible_legacy())
        for candidate_check in [check, *(old for old, _ in legacy)]:
            existing = candidate_check.final_existing(
                directory, preferred.stem, preferred.suffix, source, defer=self.publication_workers is not None)
            if existing and self.publication_workers is not None:
                return self.queue_publication(original, source_props, candidate_check, existing, existing=True)
            if existing:
                self.clean_completed(original, source_props, None, candidate_check, existing.path,
                                     record=existing.record)
                return "已验证，跳过", existing.path, candidate_check.task

        records = {}
        with phase("检查点恢复"):
            for segment in plan:
                candidate = work / f"segment-{segment.number:06d}.mp4"
                record = check.restore(segment, candidate, source)
                if record is None:
                    for old, trace in legacy:
                        record = old.restore(segment, candidate, source)
                        if record is not None:
                            record = check.adopt(segment, candidate, record, trace)
                            break
                if record:
                    records[segment.number] = record
        missing = [segment for segment in plan if segment.number not in records]
        if missing:
            self.fill_missing(local, work, source, scale, check, records, missing)
        template = records[missing[0].number if missing else 0]["media"]["stream"]
        incompatible = [segment for segment in plan
                        if records[segment.number]["media"]["stream"] != template]
        if incompatible:
            if not missing:
                # 用当前编码器实测兼容性，再决定哪些历史分段需要重做。
                self.fill_missing(local, work, source, scale, check, records, [incompatible[0]])
                template = records[incompatible[0].number]["media"]["stream"]
                incompatible = [segment for segment in plan
                                if records[segment.number]["media"]["stream"] != template]
            LOG.warning("媒体参数不兼容，重做分段：%s", [segment.number for segment in incompatible])
            if incompatible:
                self.fill_missing(local, work, source, scale, check, records, incompatible)
        self.hook("before_mux")
        target = work / f"assembled{preferred.suffix.lower()}"
        paths = []
        video_bytes = sum(record["file"]["size"] for record in records.values())
        cached_bytes = sum(path.stat().st_size for path in work.glob("segment-*.mp4"))
        free_space(work, video_bytes * 2 + source_props["size"] - cached_bytes,
                   self.settings.reserve_bytes)
        self.space.check(video_bytes + source_props["size"])
        for segment in plan:
            checkpoint, _ = check.paths(segment)
            segment_local = work / checkpoint.name
            if not segment_local.is_file():
                copy_checked(checkpoint, segment_local, records[segment.number]["file"])
            paths.append(segment_local)
        stream_templates = {identity(record["media"]["stream"]) for record in records.values()}
        if len(stream_templates) != 1:
            raise MediaError("分段 SPS/PPS、编码属性或时间基不兼容")
        media.remux(local, paths, plan, target, source)

        def validate(path):
            info, evidence, packets = media.validate_video(path, source, scale, source.frames)
            expected_stream = records[0]["media"]["stream"]
            if any(evidence["stream"][key] != expected_stream[key] for key in media.SIGNATURE):
                raise MediaError("拼接或封装改变了 H.264 视频流属性")
            for segment in plan:
                digest = hashlib.sha256()
                for packet in packets[segment.start:segment.stop]:
                    digest.update(bytes.fromhex(packet["data_hash"].split(":")[1]))
                if digest.hexdigest() != records[segment.number]["media"]["packet_sha256"]:
                    raise MediaError(f"分段 {segment.number} 拼接后帧边界或包内容发生变化")
            with phase("校验帧时间轴、音轨、字幕、章节与附件"):
                media.verify_mux(local, path, source, info)
            return evidence

        evidence = validate(target)
        for path in paths:
            path.unlink()
        self.hook("before_upload")
        published = check.publish(target, directory, preferred.stem, preferred.suffix,
                                  evidence, self.hook, defer=self.publication_workers is not None)
        self.write_metrics(check, records, started, not missing or len(missing) != len(plan))
        if isinstance(published, Publication):
            return self.queue_publication(original, source_props, check, published)
        self.clean_completed(original, source_props, None, check, published)
        return "完成", published, check.task

    def process_continuous(self, original, source_props, local, source, check, preferred, work, started):
        journal = Journal(check.directory, self.space)
        try:
            return self.finish_continuous(original, source_props, local, source, check, preferred,
                                          work, started, journal)
        except BaseException as exc:
            exc.final_verified = journal.final_verified
            exc.committed = source.frames if journal.final_verified else journal.state["encoded"]
            exc.total_frames = source.frames
            raise

    def finish_continuous(self, original, source_props, local, source, check, preferred, work,
                          started, journal):
        directory, suffix = preferred.parent, preferred.suffix.lower()
        existing = check.final_existing(directory, preferred.stem, suffix, source,
                                        defer=self.publication_workers is not None)
        if existing and self.publication_workers is not None:
            return self.queue_publication(original, source_props, check, existing, existing=True)
        if existing:
            journal.final_verified = True
            self.clean_completed(original, source_props, work, check, existing.path, record=existing.record)
            return "已验证，跳过", existing.path, check.task
        previous = journal.restore()
        LOG.info("任务 %s · 已安全提交 %s 帧", check.task, previous["encoded"])
        print(f"任务 ID {check.task}", flush=True)
        marker = load_record(self.runtime / "drive-append.json") or {}
        append = self.space.drive_mount and marker.get("root") == str(self.root.resolve()) and marker.get("passed")
        pipeline_stats = {}
        try:
            continuous.process(
                local, source, self.settings.encoding, self.settings.reuse,
                self.backend, work, journal, self.settings.checkpoint_interval,
                self.hook, append=append,
                reserve=self.settings.reserve_bytes, persist_complete=not self.settings.delete_source,
                metrics=pipeline_stats)
        finally:
            LOG.info("流水线性能 %s", json.dumps(pipeline_stats, ensure_ascii=False))
        self.hook("before_mux")
        size = (sum(record["media"]["size"] for record in journal.records)
                + sum(path.stat().st_size for path in journal.local_tail))
        estimated = size + source_props["size"]
        for generation in list(journal.local_media):
            if shutil.disk_usage(work).free >= estimated + self.settings.reserve_bytes:
                break
            for part in journal.local_media.pop(generation):
                part.unlink()
        free_space(work, estimated, self.settings.reserve_bytes)
        target = work / f"assembled{suffix}"
        media.mux_video(local, ["-f", "mp4", "-i", "pipe:0"], target, source,
                        write_video=lambda stream: journal.write_video(stream, include_local=True))
        self.hook("before_upload")
        published = check.publish(target, directory, preferred.stem, suffix, None, self.hook,
                                  defer=self.publication_workers is not None)
        journal.final_verified = not isinstance(published, Publication)
        totals = pipeline_stats.get("totals", journal.state["totals"])
        wall_s = time.monotonic() - started
        stats = {"frames": source.frames, "inferences": totals.get("infer", 0),
                 "exact": totals.get("exact", 0), "approximate": totals.get("approximate", 0),
                 "reuse_rate": 1 - totals.get("infer", 0) / source.frames,
                 "speedup_vs_off": None}
        baseline_spec = check.spec | {"reuse": check.spec["reuse"] | {"mode": "off"}}
        baseline_task = identity(baseline_spec)
        baseline = load_record(self.root / "logs" / f"metrics-{baseline_task}.json")
        resumed = bool(previous["encoded"])
        runtime = self.backend.provenance()
        if not resumed and baseline_task == check.task:
            stats["speedup_vs_off"] = 1.0
        elif not resumed and baseline and not baseline["resumed"] and baseline["runtime"] == runtime:
            stats["speedup_vs_off"] = baseline["wall_s"] / wall_s
        atomic_record(self.root / "logs" / f"metrics-{check.task}.json",
                      {"task": check.task, "video": stats, "wall_s": wall_s, "resumed": resumed,
                       "mode": self.settings.reuse.mode, "runtime": runtime,
                       "baseline_task": baseline_task, "preencode_sha256": None,
                       "pipeline": pipeline_stats})
        if isinstance(published, Publication):
            return self.queue_publication(original, source_props, check, published)
        self.clean_completed(original, source_props, work, check, published)
        return "完成", published, check.task

    def clean_completed(self, original, source_props, work, check, published, *, record=None, remote=None):
        if not self.settings.delete_source:
            return
        with phase("清理已完成任务"):
            media.report_encoding_progress(f"成片已安全发布，正在清理任务文件和原片 · {published.name}")
            if work is not None:
                shutil.rmtree(work)
            receipt = check.receipt_path(published.parent, published.name)
            log = check.completion_log(receipt)
            if record is None:
                record = load_record(receipt)
            if not record or record["status"] != "verified":
                raise MediaError("缺少已验证的成片发布记录")
            record = record | {"spec": check.spec}
            if load_record(log) != record:
                atomic_record(log, record)
            cancel = self.publication_cancel if remote is not None else None
            self.space.confirm_record(log, record, remote=remote, cancel=cancel)
            if check.directory.is_dir():
                for path in checkpoint_files(check.directory, check.spec["schema"]):
                    path.unlink(missing_ok=True)
            for stage in published.parent.glob(f".video2x-{check.task}-*.upload"):
                if re.fullmatch(rf"\.video2x-{check.task}-[a-f0-9]{{32}}\.upload", stage.name):
                    stage.unlink(missing_ok=True)
            receipt.unlink(missing_ok=True)
            manifest = check.directory / "task.json"
            if check.directory.is_dir() and set(check.directory.iterdir()) <= {manifest}:
                manifest.unlink(missing_ok=True)
                check.directory.rmdir()
            self.remove_source(original, source_props, remote=remote)

    def remove_source(self, original, expected, *, remote=None):
        if self.settings.delete_source:
            with phase("删除已发布成片对应的源文件"):
                def stamp():
                    stat = original.stat()
                    return stat.st_size, stat.st_mtime_ns, stat.st_ino

                before = stamp()
                props = {"size": expected["size"], "sha256": expected["sha256"]}
                client = self.space.remote if remote is None else remote
                if "stamp" in expected and before != expected["stamp"]:
                    unchanged = False
                elif "stamp" in expected and client is not None:
                    cancel = self.publication_cancel if remote is not None else None
                    unchanged = client.verify(original, props, cancel=cancel)
                else:
                    unchanged = fingerprint(original) == props
                if not unchanged or stamp() != before:
                    raise MediaError(f"源文件在处理期间已变化，保留：{original}")
                original.unlink()
                LOG.info("已删除原视频：%s", original)

    def fill_missing(self, local, work, source, scale, check, records, missing):
        encoding = self.settings.encoding
        reuse = self.settings.reuse
        frame_size = media.frame_bytes(source.size)
        output_frame_size = media.frame_bytes(media.output_size(source.size, scale))
        # 一次顺序解码。已提交区间可以跳过推理，仍从源解码器读取编号。
        with media.raw_reader(local, count=missing[-1].stop) as reader:
            index = 0
            for segment in missing:
                began = time.monotonic()
                for _ in range(index, segment.start):
                    media.read_frame(reader, frame_size)
                index = segment.stop
                cached, _ = check.paths(segment)
                cached = work / cached.name
                cached.unlink(missing_ok=True)
                checkpoint_room(work, int((frame_size + output_frame_size) * segment.count * 1.15),
                                self.settings.reserve_bytes)
                self.space.check(1)
                frames = itertools.islice(iter(lambda: media.read_frame(reader, frame_size), None),
                                          segment.count)
                path = work / f"new-{segment.number:06d}.mp4"
                mapping, stats = process_segment(
                    frames, source, scale, encoding, reuse, self.backend, work, path)
                records[segment.number] = check.commit(
                    segment, path, source, mapping, stats, began, self.backend.provenance())
                path.replace(cached)
                LOG.info("分段 %s 本轮墙钟总耗时（含快照检查点） %.3fs",
                         segment.number, time.monotonic() - began)
                self.hook(f"segment:{segment.number}")
            if reader.read(1):
                raise MediaError("顺序解码产生了超出计划的帧")

    def write_metrics(self, check, records, started, resumed):
        stats = [records[index]["stats"].copy() for index in sorted(records)]
        total = summarize(stats)
        wall_s = time.monotonic() - started
        baseline_spec = check.spec | {"reuse": check.spec["reuse"] | {"mode": "off"}}
        baseline_task = identity(baseline_spec)
        baseline = load_record(self.root / "logs" / f"metrics-{baseline_task}.json")
        total["speedup_vs_off"] = None
        if baseline_task == check.task and not resumed:
            total["speedup_vs_off"] = 1.0
            for current in stats:
                current["speedup_vs_off"] = 1.0
        elif (baseline and baseline.get("task") == baseline_task and not resumed
              and not baseline["resumed"] and baseline.get("runtime") == self.backend.provenance()):
            total["speedup_vs_off"] = baseline["wall_s"] / wall_s
            for previous, current in zip(baseline["segments"], stats, strict=True):
                current["speedup_vs_off"] = previous["total_s"] / current["total_s"]
        record = {"task": check.task, "segments": stats, "video": total, "wall_s": wall_s,
                  "resumed": resumed, "mode": self.settings.reuse.mode,
                  "baseline_task": baseline_task, "runtime": self.backend.provenance()}
        path = self.root / "logs" / f"metrics-{check.task}.json"
        atomic_record(path, record)
        LOG.info("全片统计（本轮 wall_s %.3f）%s", wall_s, total)


def clean_checkpoints(root, task, *, apply=False):
    if not TASK_RE.fullmatch(task):
        raise MediaError("清理入口需要完整的 64 位任务 SHA-256")
    folder = root / "checkpoints" / task
    manifest = load_record(folder / "task.json")
    if (not manifest or manifest.get("task") != task or identity(manifest.get("spec")) != task):
        raise MediaError("任务清单不存在或无效")
    space = DriveSpace(root, None, 0, drive_mount=True)
    for path in folder.glob("publication-*.json"):
        record = load_record(path) or {}
        name = record.get("name", "")
        if (record.get("status") == "verified" and record.get("task") == task and
                name and Path(name).name == name and "/" not in name and "\\" not in name):
            final = root / "output" / name
            if final.is_file() and space.verify(final, record["file"], recovering=True):
                break
    else:
        raise MediaError("未发现当前任务已验证且内容完整的成片，保留全部检查点")
    files = checkpoint_files(folder, manifest["spec"]["schema"])
    if apply:
        for path in files:
            path.unlink()
    return files


def checkpoint_files(folder, schema):
    pattern = (r"(?:(?:commit|detect)-\d{9,}\.json|media-[a-f0-9]{32}\.(?:m4s|part)|"
               r"representatives-[a-f0-9]{32}\.(?:bin|part)|preview(?:-init)?\.mp4|preview-init\.json|"
               r"\.(?:(?:commit|detect)-\d{9,}\.json|publication-[a-f0-9]{64}\.json|task\.json|preview-init\.json)"
               r"\.[a-f0-9]{32}\.tmp|\.preview-init\.mp4\.[a-f0-9]{32}\.part)"
               if schema == 2 else r"segment-\d{6,}\.(?:mp4|json)")
    return [path for path in sorted(folder.iterdir())
            if path.is_file() and re.fullmatch(pattern, path.name)]
