"""Verify mounted writes against Google Drive server metadata."""
from __future__ import annotations

import random
import time
from pathlib import Path
from unicodedata import normalize

from common import EnvironmentError, MediaError


MY_DRIVE = Path("/content/drive/MyDrive")
API = "https://www.googleapis.com/drive/v3"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"
FIELDS = "id,name,size,sha256Checksum,mimeType"
FOLDER = "application/vnd.google-apps.folder"
PUBLICATION_FIELDS = f"{FIELDS},parents,trashed"
FINAL_CONFIRM_TIMEOUT = 300
POLL_INTERVAL = 2
REQUEST_TIMEOUT = 15


def quote(value):
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


class IncompleteSearch(MediaError):
    pass


class RemoteDrive:
    def __init__(self):
        self.session = None
        self.folders = {}
        self.retry_at = 0
        self.retry_count = 0
        self.retry_reason = ""

    def retry(self, reason, retry_after=""):
        delay = min(60, 2 ** min(self.retry_count + 1, 6) + random.random())
        if retry_after.isdecimal():
            delay = max(delay, int(retry_after))
        self.retry_at = time.monotonic() + delay
        self.retry_count += 1
        self.retry_reason = reason

    def read_response(self, response):
        status = response.status_code
        if response.ok or status == 404:
            self.retry_count = self.retry_at = 0
            self.retry_reason = ""
            return response.json() if response.ok else None
        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}
        reasons = {str(item.get("reason", "")) for key in ("errors", "details")
                   for item in error.get(key, []) if isinstance(item, dict)} - {""}
        normalized = {reason.replace("_", "").casefold() for reason in reasons}
        message = " ".join(str(error.get("message", "")).split())[:300]
        detail = f"Drive API HTTP {status}"
        if reasons:
            detail += f"（{', '.join(sorted(reasons))}）"
        if message:
            detail += f"：{message}"
        if status in {429, 500, 502, 503, 504} or (
                status == 403 and normalized & {"ratelimitexceeded", "userratelimitexceeded"}):
            self.retry(detail, response.headers.get("Retry-After", ""))
            return None
        if status == 401 or normalized & {"insufficientpermissions", "accesstokenscopeinsufficient"}:
            raise EnvironmentError(f"{detail}。请重新运行 Notebook 第 1 格核对授权。")
        raise MediaError(detail)

    def get(self, endpoint, *, deadline=None, **params):
        now = time.monotonic()
        if now < self.retry_at or (deadline is not None and now >= deadline):
            return None
        timeout = min(REQUEST_TIMEOUT, deadline - now) if deadline is not None else REQUEST_TIMEOUT
        if self.session is None:
            try:
                from google.auth import default
                from google.auth.exceptions import GoogleAuthError
                from google.auth.transport.requests import AuthorizedSession
                credentials, _ = default(scopes=[SCOPE])
            except ImportError as exc:
                raise EnvironmentError("缺少 Google Drive 只读核验依赖") from exc
            except GoogleAuthError as exc:
                raise EnvironmentError("请运行 Notebook 第 1 格并完成 Drive 只读核验授权") from exc
            self.session = AuthorizedSession(credentials, refresh_timeout=REQUEST_TIMEOUT)
        from google.auth.exceptions import GoogleAuthError
        from requests.exceptions import RequestException
        try:
            with self.session.get(f"{API}/{endpoint}", params=params, timeout=timeout,
                                  max_allowed_time=timeout) as response:
                return self.read_response(response)
        except GoogleAuthError as exc:
            raise EnvironmentError("Google Drive 只读授权无法刷新，请重新运行 Notebook 第 1 格") from exc
        except RequestException:
            self.retry("Drive API 网络请求失败")
            return None

    def children(self, directory, name=None, *, deadline=None):
        parent = self.folder(directory, deadline=deadline)
        if parent is None:
            return None if self.retry_reason else []
        query = [f"{quote(parent)} in parents", "trashed = false"]
        if name is not None:
            query.append(f"name = {quote(name)}")
        return self.list_files(" and ".join(query), FIELDS, deadline=deadline)

    def list_files(self, query, fields, *, deadline):
        files = {}
        tokens = set()
        params = {"q": query, "fields": f"nextPageToken,incompleteSearch,files({fields})",
                  "pageSize": 100, "spaces": "drive", "corpora": "user",
                  "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        while True:
            result = self.get("files", deadline=deadline, **params)
            if result is None:
                return None
            if result.get("incompleteSearch"):
                raise IncompleteSearch("Drive API 搜索不完整")
            files.update((item["id"], item) for item in result.get("files", []))
            if not (token := result.get("nextPageToken")):
                return list(files.values())
            if token in tokens:
                raise IncompleteSearch("Drive API 重复返回同一分页令牌")
            tokens.add(token)
            params["pageToken"] = token

    @staticmethod
    def is_publication(item, parent, name):
        return (not item.get("trashed") and parent in item.get("parents", [])
                and normalize("NFC", item["name"]) == normalize("NFC", name))

    def find_publication(self, parent, name, *, deadline):
        # Try the name alone first, as in the direct API probe. The directory listing
        # also covers names whose Unicode representation differs from the mount.
        incomplete = None
        for clause in (f"name = {quote(name)}", f"{quote(parent)} in parents"):
            try:
                items = self.list_files(f"trashed = false and {clause}", PUBLICATION_FIELDS, deadline=deadline)
            except IncompleteSearch as exc:
                incomplete = exc
                continue
            if items is None:
                return None
            candidates = [item for item in items if self.is_publication(item, parent, name)]
            if candidates:
                return candidates
        if incomplete is not None:
            raise incomplete
        return []

    def publication_metadata(self, path, parent, file_id, *, deadline):
        if parent is None:
            parent = self.folder(path.parent, deadline=deadline)
            if parent is None:
                return (None if self.retry_reason else []), None, None
        if file_id is None:
            candidates = self.find_publication(parent, path.name, deadline=deadline)
            if not candidates or len(candidates) != 1:
                return candidates, parent, None
            file_id = candidates[0]["id"]
        item = self.get(f"files/{file_id}", fields=PUBLICATION_FIELDS,
                        supportsAllDrives="true", deadline=deadline)
        if item is not None:
            if self.is_publication(item, parent, path.name):
                return [item], parent, file_id
            return [], parent, None
        if not self.retry_reason and time.monotonic() < deadline:
            # The ID is no longer visible. Discover the published name again.
            file_id = None
        return None, parent, file_id

    def folder(self, directory, *, deadline=None):
        if directory in self.folders:
            return self.folders[directory]
        if directory == MY_DRIVE:
            root = self.get("files/root", fields="id", deadline=deadline)
            file_id = root["id"] if root is not None else None
        else:
            directory.relative_to(MY_DRIVE)
            options = self.children(directory.parent, directory.name, deadline=deadline)
            folders = [item["id"] for item in options or [] if item["mimeType"] == FOLDER]
            if len(folders) > 1:
                raise MediaError(f"Drive 有多个同名远端目录：{directory}")
            file_id = folders[0] if folders else None
        if file_id is not None:
            self.folders[directory] = file_id
        return file_id

    @staticmethod
    def matches(item, props):
        return (item.get("size") == str(props["size"])
                and item.get("sha256Checksum") == props["sha256"])

    def verify(self, path, props, *, timeout=600, resumable=False, progress=None,
               publication=False, cancel=None):
        started = time.monotonic()
        deadline = started + timeout
        reason = "正在查找远端文件"
        file_id = parent = None
        if progress is not None:
            progress(0, timeout, reason)
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                return False
            try:
                if publication:
                    items, parent, file_id = self.publication_metadata(path, parent, file_id, deadline=deadline)
                else:
                    items = self.children(path.parent, path.name, deadline=deadline)
            except IncompleteSearch as exc:
                items = None
                reason = str(exc)
            else:
                if items is None:
                    reason = (f"Drive API 正在重试 · {self.retry_reason}"
                              if self.retry_reason else "等待 Drive API 响应")
            if items is not None:
                if len(items) > 1:
                    raise MediaError(f"Drive 有多个同名远端文件：{path.name}")
                if not items:
                    reason = "远端尚未列出正式文件"
                elif items[0].get("size") != str(props["size"]):
                    actual = items[0].get("size", "未返回")
                    reason = f"文件大小未确认（远端 {actual}，预期 {props['size']:,} B）"
                elif not items[0].get("sha256Checksum"):
                    reason = "大小一致，等待 Drive 返回 SHA-256"
                elif not self.matches(items[0], props):
                    reason = "大小一致，远端 SHA-256 与本地不匹配"
                else:
                    if progress is not None:
                        progress(time.monotonic() - started, timeout, "文件大小和 SHA-256 已核对")
                    return True
                if resumable and (not publication or items):
                    return False
            now = time.monotonic()
            if progress is not None:
                progress(now - started, timeout, reason)
            if publication:
                delay = max(0, min(deadline - now, POLL_INTERVAL))
                if cancel is not None:
                    cancel.wait(delay)
                else:
                    time.sleep(delay)
            elif progress is not None:
                # Show elapsed time during backoff without sending extra API requests.
                time.sleep(max(0, min(deadline - now, 2)))
            else:
                self.pause(deadline)
        raise MediaError(f"Drive 服务器确认超时（{timeout:g} 秒）：{path.name} · {reason}")

    def pause(self, deadline):
        now = time.monotonic()
        time.sleep(max(0, min(deadline - now, max(2, self.retry_at - now))))

    def index(self, directory, *, timeout=30):
        deadline = time.monotonic() + timeout
        reason = ""
        while True:
            try:
                items = self.children(directory, deadline=deadline)
                if items is not None:
                    break
                reason = self.retry_reason or reason
            except IncompleteSearch as exc:
                reason = str(exc)
            if time.monotonic() >= deadline:
                detail = f"。最近错误：{reason}" if reason else ""
                raise MediaError(f"无法读取 Drive 服务器检查点目录：{directory.name}{detail}")
            self.pause(deadline)
        by_name = {}
        for item in items:
            name = item["name"]
            if name in by_name:
                raise MediaError(f"Drive 检查点目录有多个同名远端文件：{name}")
            by_name[name] = item
        return by_name

    def available(self):
        response = self.get("about", fields="storageQuota(limit,usage)")
        quota = response.get("storageQuota", {}) if response is not None else {}
        return max(0, int(quota["limit"]) - int(quota["usage"])) if "limit" in quota else None
