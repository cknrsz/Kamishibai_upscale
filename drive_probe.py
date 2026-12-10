"""Opt-in Colab measurement of the actual traffic caused by a mounted append."""
from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from common import MediaError, atomic_record


MIB = 1024**2
SIZES = (64 * MIB, 512 * MIB, 2 * 1024 * MIB)
APPEND = 16 * MIB
API = "https://www.googleapis.com/drive/v3/files"


def counter_path():
    with Path("/proc/net/route").open() as routes:
        next(routes)
        for line in routes:
            interface, destination, *_ = line.split()
            if destination == "00000000":
                return Path("/sys/class/net") / interface / "statistics" / "tx_bytes"
    raise MediaError("找不到 Colab 默认网络接口")


def tx_bytes(counter):
    return int(counter.read_text())


def request(url, token, *, byte_range=None):
    headers = {"Authorization": f"Bearer {token}"}
    if byte_range is not None:
        headers["Range"] = byte_range
    try:
        return urlopen(Request(url, headers=headers), timeout=15)
    except HTTPError as exc:
        if exc.code in (404, 416):
            return None
        raise MediaError(f"Drive API 读取失败（HTTP {exc.code}），请核对只读授权") from exc
    except URLError as exc:
        raise MediaError(f"Drive API 无法读回：{exc.reason}") from exc


def remote_id(name, token, timeout=600):
    query = urlencode({"q": f"name = '{name}' and trashed = false", "fields": "files(id)"})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = request(f"{API}?{query}", token)
        if response is not None:
            with response:
                files = json.load(response)["files"]
            if files:
                return files[0]["id"]
        time.sleep(2)
    raise MediaError("写入后远端 Drive 文件未出现")


def wait_remote(file_id, size, tail, token, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = request(f"{API}/{file_id}?alt=media", token,
                           byte_range=f"bytes={size - len(tail)}-{size - 1}")
        if response is not None:
            with response:
                if (response.status == 206
                        and response.headers.get("Content-Range", "").endswith(f"/{size}")
                        and response.read(len(tail) + 1) == tail):
                    return
        time.sleep(2)
    raise MediaError("在期限内未能通过 Drive API 读回追加内容")


def measure(root, runtime):
    token = os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN")
    if not token:
        raise MediaError("Drive 测速需要 GOOGLE_DRIVE_ACCESS_TOKEN（Drive 只读访问令牌）")
    if not Path("/content/drive") in root.parents:
        raise MediaError("Drive 测速须在真实 Colab 挂载目录下运行")
    counter = counter_path()
    marker = runtime / "drive-append.json"
    marker.unlink(missing_ok=True)
    trials = []
    for history in SIZES:
        path = root / f"video2x-append-probe-{uuid.uuid4().hex}.bin"
        size = history
        try:
            with path.open("xb") as file:
                for _ in range(history // MIB):
                    block = os.urandom(MIB)
                    file.write(block)
                file.flush()
                os.fsync(file.fileno())
            file_id = remote_id(path.name, token)
            wait_remote(file_id, size, block[-65536:], token)
            for trial in range(1, 4):
                payload = os.urandom(APPEND)
                baseline_tx, baseline_start = tx_bytes(counter), time.monotonic()
                time.sleep(2)
                baseline = (tx_bytes(counter) - baseline_tx) / (time.monotonic() - baseline_start)
                tx_start, started = tx_bytes(counter), time.monotonic()
                with path.open("ab") as file:
                    file.write(payload)
                    file.flush()
                    os.fsync(file.fileno())
                local_s = time.monotonic() - started
                size += len(payload)
                wait_remote(file_id, size, payload[-65536:], token)
                elapsed = time.monotonic() - started
                sent = max(0, round(tx_bytes(counter) - tx_start - baseline * elapsed))
                result = {"history_bytes": history, "trial": trial, "append_bytes": APPEND,
                          "local_s": local_s, "remote_s": elapsed, "upload_bytes": sent}
                trials.append(result)
                print(json.dumps(result), flush=True)
        finally:
            path.unlink(missing_ok=True)
    medians = [statistics.median(item["remote_s"] for item in trials
                                if item["history_bytes"] == history) for history in SIZES]
    passed = all(row["upload_bytes"] <= 2 * APPEND for row in trials) and medians[-1] <= 2 * medians[0]
    result = {"root": str(root), "passed": passed, "median_remote_s": medians, "trials": trials}
    atomic_record(marker, result)
    atomic_record(root / "logs" / "drive-append-probe.json", result)
    print("Drive 单文件追加已通过验收" if passed else "继续使用增量碎片保存检查点", flush=True)
    return result
