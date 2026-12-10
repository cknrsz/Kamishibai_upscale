"""Incremental, recoverable video and frame mappings for one Colab task."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

from common import LOG, MediaError, atomic_record, canonical, fingerprint, identity, load_record
from storage import DriveSpace, stored_copy


def transfer(source, target, size, whole=None):
    digest = hashlib.sha256()
    while size:
        data = source.read(min(size, 4 * 1024**2))
        if not data:
            raise MediaError("Drive 检查点数据截断")
        if target is not None:
            target.write(data)
        digest.update(data)
        if whole is not None:
            whole.update(data)
        size -= len(data)
    return digest.hexdigest()


class Journal:
    def __init__(self, directory, space=None):
        self.directory = directory
        self.space = space
        self.init_path = directory / "preview-init.mp4"
        self.preview = directory / "preview.mp4"
        self.records = []
        self.local_media = {}
        self.local_tail = []
        self.runtime_init = None
        self.final_verified = False
        self.restored_legacy = None
        self.writer = None
        self.append_digest = None
        self.remote_index = None

    @property
    def state(self):
        if self.records:
            return self.restored_legacy or self.records[-1]
        return {"encoded": 0, "ready": 0, "sequence": 0, "dts": 0, "rep": None,
                "history": 0, "totals": {}, "end": 0, "generation": None}

    def path(self, index):
        return self.directory / f"commit-{index:09d}.json"

    def detection_path(self, start):
        return self.directory / f"detect-{start:09d}.json"

    def restore_detection(self, start, stop, ref):
        paths = sorted((path for path in self.directory.glob("detect-*.json")
                        if re.fullmatch(r"detect-\d{9,}\.json", path.name)),
                       key=lambda path: int(path.stem.removeprefix("detect-")))
        if not paths:
            return []
        remote = self.space.remote if self.space is not None else None
        if remote is not None and self.remote_index is None:
            self.remote_index = remote.index(self.directory)
        recovered = []
        for path in paths:
            position = start + len(recovered)
            first = int(path.stem.removeprefix("detect-"))
            if first > position:
                break
            record = load_record(path)
            if record is None:
                continue
            rows = record.get("rows")
            if (not isinstance(rows, list) or not position < first + len(rows) <= stop
                    or record.get("sha256") != identity(rows)):
                continue
            if remote is not None and not remote.matches(
                    self.remote_index.get(path.name, {}),
                    {"size": len(canonical(record)), "sha256": identity(record)}):
                continue
            accepted = []
            active = ref
            for index, row in enumerate(rows[position - first:], position):
                if not isinstance(row, list) or len(row) != 3:
                    break
                rep, action, history = row
                if (type(rep) is not int or type(history) is not int or history < 0
                        or not (action == "infer" and rep == index
                                or action in ("exact", "approximate") and rep == active)):
                    break
                active = rep
                accepted.append((rep, action, history))
            else:
                recovered.extend(accepted)
                ref = active
        return recovered

    def commit_detection(self, start, rows, processes):
        record = {"rows": rows, "sha256": identity(rows)}
        if self.space.remote is not None and processes is not None:
            self.submit({"detection": start, "record": record}, processes)
        else:
            self.write_detection(start, record)

    def write_detection(self, start, record):
        path = self.detection_path(start)
        atomic_record(path, record)
        self.space.confirm_record(path, record)

    def media_copy(self, record, target=None):
        item = record["media"]
        if not item["size"]:
            return
        with (self.directory / item["name"]).open("rb") as stream:
            stream.seek(item["offset"])
            if transfer(stream, target, item["size"]) != item["sha256"]:
                raise MediaError("Drive 视频碎片摘要不符")

    def restore(self):
        self.records.clear()
        self.restored_legacy = None
        self.remote_index = None
        init_record = load_record(self.directory / "preview-init.json")
        if not init_record or not self.init_path.is_file():
            return self.state
        init_file = init_record.get("file")
        if not isinstance(init_file, dict) or not {"size", "sha256"} <= init_file.keys():
            return self.state
        remote = self.space.remote if self.space is not None else None
        index = self.remote_index = remote.index(self.directory) if remote is not None else None
        if index is not None and not (
                remote.matches(index.get(self.init_path.name, {}), init_file)
                and remote.matches(index.get("preview-init.json", {}),
                                   {"size": len(canonical(init_record)), "sha256": identity(init_record)})):
            return self.state

        legacy_mapping = []
        append_records = []
        append_item = index.get(self.preview.name, {}) if index is not None else None
        try:
            if fingerprint(self.init_path) != init_file:
                return self.state
            last = self.state
            while record := load_record(self.path(len(self.records))):
                encoded, ready = record["encoded"], record["ready"]
                current_format = record.get("version") == 2
                if index is not None and not remote.matches(
                        index.get(self.path(len(self.records)).name, {}),
                        {"size": len(canonical(record)), "sha256": identity(record)}):
                    break
                first = last["encoded"] if current_format else last["ready"]
                if (record["parent"] != last["generation"]
                        or record["from_encoded"] != last["encoded"]
                        or (not current_format and record["from_ready"] != first)
                        or encoded < last["encoded"] or encoded > ready
                        or first + len(record["mapping"]) != ready
                        or (current_format and (encoded != ready or encoded == first))
                        or (encoded > last["encoded"]) != bool(record["media"]["size"])
                        or record["dts"] < last["dts"] or record["sequence"] < last["sequence"]):
                    break
                if current_format:
                    if (record["dts"] <= last["dts"] or record["sequence"] <= last["sequence"]
                            or record["rep"] != record["mapping"][-1][0]
                            or ("pixel_hashes" in record
                                and len(record["pixel_hashes"]) != len(record["mapping"]))):
                        break
                if record["media"]["name"] == self.preview.name:
                    offset = last["end"] or init_file["size"]
                    if (record["media"]["offset"] != offset
                            or record["end"] != offset + record["media"]["size"]):
                        break
                    if append_item is not None:
                        append_records.append((len(self.records), record))
                    elif not last["end"]:
                        with self.preview.open("rb") as stream:
                            if transfer(stream, None, offset) != init_file["sha256"]:
                                break
                if index is None:
                    self.media_copy(record)
                elif record["media"]["name"] != self.preview.name and record["media"]["size"]:
                    if not remote.matches(index.get(record["media"]["name"], {}), record["media"]):
                        break
                if not current_format:
                    legacy_mapping.extend(record["mapping"])
                self.records.append(record)
                last = record
        except (OSError, KeyError, TypeError, ValueError, MediaError) as exc:
            LOG.warning("检查点回退至已确认的历史：%s", exc)
        if append_records:
            newest = append_records[-1][1]["media"].get("whole")
            if newest is None or not remote.matches(append_item, newest):
                rollback = self.verify_appended_prefix(append_records, append_item, init_file)
                if rollback is not None:
                    del self.records[rollback:]
        if self.records and self.records[-1].get("version") != 2:
            last = self.records[-1]
            count = last["encoded"]
            prefix = legacy_mapping[:count]
            if count and len(prefix) == count:
                tail = count
                while tail and prefix[tail - 1][1] == "exact":
                    tail -= 1
                action = prefix[tail - 1][1] if tail else None
                self.restored_legacy = last | {
                    "ready": count, "rep": prefix[-1][0], "history": None,
                    "legacy_history": (action, count - tail),
                    "totals": dict(Counter(kind for _, kind in prefix)),
                }
            else:
                self.records.clear()
        return self.state

    def verify_appended_prefix(self, records, remote_item, initial):
        """Check old append records or a server file with an uncommitted suffix."""
        first = records[0][0]
        if not (sha := remote_item.get("sha256Checksum")):
            return first
        try:
            size = int(remote_item["size"])
            whole = hashlib.sha256()
            with self.preview.open("rb") as stream:
                if size < initial["size"] or transfer(stream, None, initial["size"], whole) != initial["sha256"]:
                    return first
                for position, record in records:
                    item = record["media"]
                    if stream.tell() + item["size"] > size:
                        break
                    if item["size"] and transfer(stream, None, item["size"], whole) != item["sha256"]:
                        break
                else:
                    position = None
                while stream.tell() < size:
                    data = stream.read(min(size - stream.tell(), 4 * 1024**2))
                    if not data:
                        return first
                    whole.update(data)
            return position if whole.hexdigest() == sha else first
        except (OSError, KeyError, ValueError, MediaError):
            return first

    def commit(self, init, local_parts, snapshot, scratch, *, append=False, processes=None):
        index, last = len(self.records), self.state
        if self.space.remote is not None and processes is not None:
            request = {"remaining": self.space.remaining,
                       "init": init.hex(), "parts": list(map(str, local_parts)),
                       "snapshot": snapshot, "scratch": str(scratch), "append": append,
                       "index": index,
                       "last": {key: last[key] for key in ("encoded", "end", "generation")
                                if key in last} | {"media": last.get("media")}}
            response = self.submit(request, processes)
            record, self.space.remaining = response["record"], response["remaining"]
        else:
            record = self.write_commit(init, local_parts, snapshot, scratch, append, index, last)
        self.records.append(record)
        self.restored_legacy = None
        self.local_media[record["generation"]] = local_parts
        return record

    def submit(self, request, processes):
        name = "checkpoint-transfer"
        if self.writer is None:
            self.writer = processes.start(name, [
                sys.executable, "-B", "-m", "journal", self.directory, self.space.path,
                self.space.reserve,
            ], cwd=Path(__file__).resolve().parent, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, priority=5)
        try:
            self.writer.stdin.write(canonical(request) + b"\n")
            self.writer.stdin.flush()
            output = self.writer.stdout.readline()
        except BrokenPipeError:
            processes.check(name, concise=True)
            raise
        if not output:
            processes.check(name, concise=True)
            raise MediaError("Drive 提交进程提前退出")
        return json.loads(output)

    def close_writer(self):
        if self.writer is not None:
            try:
                self.writer.stdin.close()
            except BrokenPipeError:
                pass
            self.writer.wait()

    def write_commit(self, init, local_parts, snapshot, scratch, append, index, last):
        generation = uuid.uuid4().hex
        if not index:
            initial = scratch / "init.mp4"
            initial.write_bytes(init)
            info = {"size": len(init), "sha256": hashlib.sha256(init).hexdigest()}
            stored_copy(initial, self.init_path, info, self.space)
            path = self.directory / "preview-init.json"
            atomic_record(path, {"file": info})
            self.space.confirm_record(path, {"file": info})
        append = append and (not index or last["media"]["name"] == self.preview.name)
        if append and index and self.space.remote is not None and "whole" not in last["media"]:
            # Keep old append previews intact when their original records have no entire-file digest.
            append = False
        size = sum(path.stat().st_size for path in local_parts)

        def append_parts(stream, whole=None):
            digest = hashlib.sha256()
            for path in local_parts:
                with path.open("rb") as part:
                    while block := part.read(4 * 1024**2):
                        stream.write(block)
                        digest.update(block)
                        if whole is not None:
                            whole.update(block)
            stream.flush()
            os.fsync(stream.fileno())
            return {"size": size, "sha256": digest.hexdigest()}

        end = 0
        if append:
            offset = last["end"] or len(init)
            init_size = 0 if last["end"] else len(init)
            self.space.check(size + init_size)
            if init_size:
                with self.preview.open("wb") as preview:
                    preview.write(init)
            if self.space.remote is not None and (
                    self.append_digest is None or self.preview.stat().st_size != offset):
                whole = hashlib.sha256()
                with self.preview.open("rb") as preview:
                    remaining = offset
                    while remaining:
                        block = preview.read(min(remaining, 4 * 1024**2))
                        if not block:
                            raise MediaError("续写前 Drive 预览前缀已截断")
                        whole.update(block)
                        remaining -= len(block)
                expected = last["media"]["whole"]["sha256"] if index else hashlib.sha256(init).hexdigest()
                if whole.hexdigest() != expected:
                    raise MediaError("续写前 Drive 预览的已提交前缀摘要不符")
                self.append_digest = whole
            if self.preview.stat().st_size != offset:
                with self.preview.open("r+b") as preview:
                    preview.truncate(offset)
            with self.preview.open("ab") as preview:
                props = append_parts(preview, self.append_digest)
            end = offset + size
            media = props | {"name": self.preview.name, "offset": offset}
            if self.append_digest is None:
                self.media_copy({"media": media})
            else:
                media["whole"] = {"size": end, "sha256": self.append_digest.hexdigest()}
                self.space.verify(self.preview, media["whole"])
            self.space.debit(size + init_size)
        else:
            name = f"media-{generation}.m4s"
            target = self.directory / name
            self.space.check(size)
            temporary = target.with_suffix(".part")
            try:
                with temporary.open("xb") as file:
                    props = append_parts(file)
                media = props | {"name": name, "offset": 0}
                os.replace(temporary, target)
                if not self.space.verify(target, media):
                    raise MediaError("Drive 视频碎片摘要不符")
                self.space.debit(size)
            finally:
                temporary.unlink(missing_ok=True)

        record = snapshot | {"version": 2, "parent": last["generation"], "generation": generation,
                             "from_encoded": last["encoded"], "media": media, "end": end}
        path = self.path(index)
        atomic_record(path, record)
        self.space.confirm_record(path, record)
        return record

    def write_video(self, output, *, include_local=False):
        if not self.state["encoded"] and not (include_local and self.local_tail):
            raise MediaError("尚无已提交、可播放的画面")
        if include_local and self.runtime_init is not None:
            output.write(self.runtime_init)
        else:
            with self.init_path.open("rb") as initial:
                shutil.copyfileobj(initial, output)
        for record in self.records:
            paths = self.local_media.get(record["generation"]) if include_local else None
            if paths is None:
                self.media_copy(record, output)
            else:
                for path in paths:
                    with path.open("rb") as part:
                        shutil.copyfileobj(part, output, length=1024**2)
        if include_local:
            for path in self.local_tail:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, output, length=1024**2)

    def materialize(self, target):
        with Path(target).open("wb") as output:
            self.write_video(output)


if __name__ == "__main__":
    directory, root, reserve = sys.argv[1:]
    space = DriveSpace(Path(root), None, int(reserve), drive_mount=True)
    journal = Journal(Path(directory), space)
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if "detection" in request:
            journal.write_detection(request["detection"], request["record"])
            print("{}", flush=True)
            continue
        space.remaining = request["remaining"]
        record = journal.write_commit(bytes.fromhex(request["init"]), list(map(Path, request["parts"])),
                                      request["snapshot"], Path(request["scratch"]), request["append"],
                                      request["index"], request["last"])
        print(json.dumps({"record": record, "remaining": space.remaining}), flush=True)
