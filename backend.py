from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import config
from common import (LOG, EnvironmentError, atomic_record, command, copy_checked, copy_synced,
                     fingerprint, phase, sha256)

VERSION = "6.4.0"
APPIMAGE = f"https://github.com/k4yt3x/video2x/releases/download/{VERSION}/Video2X-x86_64.AppImage"


@dataclass(frozen=True)
class Inference:
    model: str = config.REALCUGAN_MODEL
    noise: int = -1
    threads: int = 1
    syncgap: int = 3

    def __post_init__(self):
        if self.model not in {"models-se", "models-nose", "models-pro"}:
            raise EnvironmentError(f"不支持的 Real-CUGAN 模型目录：{self.model}")
        if not -1 <= self.noise <= 3 or self.threads < 1 or not 0 <= self.syncgap <= 3:
            raise EnvironmentError("Real-CUGAN noise、threads 或 syncgap 超出支持范围")

    def files(self, scale):
        usage = {-1: "conservative", 0: "no-denoise"}.get(self.noise, f"denoise{self.noise}x")
        base = Path("models", "realcugan", self.model, f"up{scale}x-{usage}")
        return [base.with_suffix(ext) for ext in (".param", ".bin")]


def gpu_icd(runtime):
    # 使用当前驱动的 NVIDIA 用户态 ICD。清除继承的驱动/层选择，拒绝 Mesa。
    candidates = []
    for folder in ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"):
        for manifest in sorted(Path(folder).glob("*nvidia*.json")):
            try:
                details = json.loads(manifest.read_text())
                library = details["ICD"]["library_path"]
                if "/" in library and not library.startswith("/"):
                    library = str((manifest.parent / library).resolve())
                if "_nvidia.so" in library:
                    candidates.append((library, details["ICD"]["api_version"]))
            except (OSError, KeyError, ValueError):
                LOG.warning("无法读取 NVIDIA ICD：%s", manifest)
    candidates += [("libEGL_nvidia.so.0", "1.1.0"), ("libGLX_nvidia.so.0", "1.1.0")]
    for library, api in candidates:
        try:
            handle = ctypes.CDLL(library)
            getattr(handle, "vk_icdGetInstanceProcAddr")
        except (OSError, AttributeError):
            continue
        path = runtime / "nvidia-icd.json"
        atomic_record(path, {"file_format_version": "1.0.0",
                             "ICD": {"library_path": library, "api_version": api}})
        env = os.environ.copy()
        for key in ("VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
                    "VK_INSTANCE_LAYERS", "VK_LAYER_PATH", "VK_ADD_LAYER_PATH"):
            env.pop(key, None)
        env.update(VK_DRIVER_FILES=str(path), VK_ICD_FILENAMES=str(path),
                   VK_LOADER_LAYERS_DISABLE="~implicit~", XDG_RUNTIME_DIR=str(runtime),
                   LC_ALL="C")
        try:
            result = command(["vulkaninfo", "--summary"], error=EnvironmentError, env=env,
                             timeout=30).decode()
        except EnvironmentError:
            LOG.warning("当前 ICD 初始化失败：%s", library)
            continue
        if re.search(r"vendorID\s*=\s*0x10de\b", result, re.I) and not re.search(
                r"deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_CPU", result):
            LOG.info("NVIDIA Vulkan ICD %s：\n%s", library, result)
            return env
    raise EnvironmentError("当前 Colab 预装驱动无法提供可用的 NVIDIA Vulkan ICD")


class Video2X:
    raw_stream_output = True

    def __init__(self, app, runtime, drive_weights, inference=Inference(), device=None, *,
                 scales=(2, 4)):
        self.inference = inference
        self.runtime = runtime.resolve()
        self.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.app = app.resolve()
        self.binary = self.app / "usr/bin/video2x"
        self.model_root = self.runtime / "model-resources"
        self.verified_weights = {}
        with phase("GPU 与关键依赖检测"):
            for name in (config.FFMPEG_COMMAND, config.FFPROBE_COMMAND, config.NVIDIA_SMI_COMMAND,
                         "vulkaninfo"):
                if not shutil.which(name):
                    raise EnvironmentError(f"缺少关键依赖 {name}")
            self.env = gpu_icd(self.runtime)
            self.env["APPDIR"] = str(self.app)
            library_dirs = [self.app / suffix for suffix in
                            ("usr/lib", "usr/lib/x86_64-linux-gnu", "lib")]
            existing = self.env.get("LD_LIBRARY_PATH")
            libpath = [str(path) for path in library_dirs if path.is_dir()]
            if existing:
                libpath.append(existing)
            self.env["LD_LIBRARY_PATH"] = os.pathsep.join(libpath)
            message = self.video2x("--version").decode("utf-8", "replace")
            if not re.search(r"Video2X version\s+6\.4\.0\b", message, re.I):
                raise EnvironmentError(f"需要 Video2X {VERSION}：{message}")
            devices = self.video2x("--list-devices").decode("utf-8", "replace")
            self.device, name, pci_id = self.select_device(devices, device)
            gpu = self.gpu_status(pci_id, name)
            self.hardware = {key: gpu[key] for key in ("name", "driver", "total", "pci_id")}
            self.telemetry_bus = gpu["bus"]
            LOG.info("选中 Video2X Vulkan GPU %s：%s", self.device, gpu)
            self.check_memory = (pci_id, name)
            if b"Encoder libx264" not in command(
                    [config.FFMPEG_COMMAND, "-hide_banner", "-h", "encoder=libx264"],
                    error=EnvironmentError):
                raise EnvironmentError("FFmpeg 缺少 libx264")
            self.ffmpeg_version = command([config.FFMPEG_COMMAND, "-version"]).decode()
            self.ffprobe_version = command([config.FFPROBE_COMMAND, "-version"]).decode()
            if b"-fps_mode" not in command(
                    [config.FFMPEG_COMMAND, "-hide_banner", "-h", "full"], error=EnvironmentError):
                raise EnvironmentError("FFmpeg 缺少 -fps_mode，请使用当前 Colab 24.04 GPU 运行时")
            self.asset_hash = (self.app / ".appimage-sha256").read_text().strip()
            if not re.fullmatch(r"[a-f0-9]{64}", self.asset_hash):
                raise EnvironmentError("AppImage 的 SHA-256 记录缺失或无效")
            self.binary_hash = sha256(self.binary)
        with phase("核对官方模型并复制到本地"):
            self.weights = self.prepare_weights(drive_weights, scales)

    def video2x(self, *args):
        return command([self.binary, *args], env=self.env, error=EnvironmentError, timeout=60)

    @staticmethod
    def select_device(output, requested):
        candidates = []
        for group in re.split(r"(?m)(?=^\d+\. )", output):
            match = re.match(r"(\d+)\. (.+)\n", group)
            pci = re.search(r"Device ID:\s*0x([a-f0-9]+)", group, re.I)
            if match and pci and re.search(r"Type: (?:Discrete|Virtual) GPU", group):
                candidates.append((int(match[1]), match[2].strip(), int(pci[1], 16)))
        LOG.info("Video2X Vulkan 输出：\n%s", output)
        selected = [item for item in candidates if requested is None or requested == item[0]]
        if not selected:
            raise EnvironmentError("Video2X 未列出所选 NVIDIA Vulkan GPU")
        return selected[0]

    @staticmethod
    def gpu_status(pci_id, name):
        query = ["name", "driver_version", "memory.total", "memory.free", "pci.device_id",
                 "utilization.gpu", "pci.bus_id"]
        rows = command([config.NVIDIA_SMI_COMMAND, f"--query-gpu={','.join(query)}",
                        "--format=csv,noheader,nounits"], error=EnvironmentError).decode()
        matches = []
        for row in rows.strip().splitlines():
            gpu, driver, total, free, pci, utilization, bus = map(str.strip, row.split(","))
            if int(pci, 16) >> 16 == pci_id and (
                    gpu.lower() in name.lower() or name.lower() in gpu.lower()):
                matches.append(dict(name=gpu, driver=driver, total=int(total), free=int(free),
                                    pci_id=pci, utilization=utilization, bus=bus))
        if len(matches) != 1:
            raise EnvironmentError("无法唯一对应 Video2X Vulkan 设备与 nvidia-smi NVIDIA GPU")
        return matches[0]

    @staticmethod
    def weight_stamp(path):
        state = path.stat()
        return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns

    def verify_local_weight(self, path, expected, stamp):
        if sha256(path) != expected or self.weight_stamp(path) != stamp:
            raise EnvironmentError(f"本地模型内容已变化：{path}")
        self.verified_weights[path] = stamp

    def prepare_weights(self, drive_weights, scales):
        result = {}
        records = {"release": VERSION, "source": APPIMAGE, "appimage_sha256": self.asset_hash,
                   "files": {}}
        for scale in scales:
            result[scale] = {}
            for rel in self.inference.files(scale):
                shipped = self.app / "usr/share/video2x" / rel
                if not shipped.is_file():
                    raise EnvironmentError(f"官方 AppImage 未提供此权重：{rel}")
                expected = fingerprint(shipped)
                persistent = drive_weights / f"video2x-{VERSION}" / rel
                persistent.parent.mkdir(parents=True, exist_ok=True)
                if not persistent.exists():
                    staged = persistent.with_name(f".{persistent.name}.{uuid.uuid4().hex}.part")
                    try:
                        copy_checked(shipped, staged, expected)
                        if not persistent.exists():
                            os.replace(staged, persistent)
                    finally:
                        staged.unlink(missing_ok=True)
                if fingerprint(persistent) != expected:
                    raise EnvironmentError(f"Drive 模型 SHA-256 与原版不同：{persistent}")
                local = self.model_root / rel
                local.parent.mkdir(parents=True, exist_ok=True)
                if local.exists():
                    try:
                        self.verify_local_weight(local, expected["sha256"], self.weight_stamp(local))
                    except EnvironmentError:
                        local.unlink()
                if not local.exists():
                    copy_synced(persistent, local)
                    self.verify_local_weight(local, expected["sha256"], self.weight_stamp(local))
                result[scale][rel.as_posix()] = expected["sha256"]
                records["files"][rel.as_posix()] = expected | {"drive": str(persistent),
                                                             "load_path": str(local)}
                LOG.info("模型 %s SHA-256 %s，实际候选 %s", rel, expected["sha256"], local)
        if scales == (2, 4):
            atomic_record(drive_weights / f"video2x-{VERSION}" /
                          f"{self.inference.model}-{self.inference.noise}-manifest.json", records)
        return result

    def signature(self, scale):
        return {
            "backend": "Video2X/ncnn/Vulkan", "version": VERSION,
            "appimage_sha256": self.asset_hash, "binary_sha256": self.binary_hash,
            "weights": self.weights[scale],
            "inference": asdict(self.inference) | {
                "tta": False, "prepadding": {2: 18, 4: 19}[scale],
                "syncgap_effective": 0 if self.inference.model == "models-nose" else self.inference.syncgap,
                "tiles": "upstream-auto-ncnn-heap-budget", "required_free_vram_mib": 4096,
                "decode": "none", "conversion": "video2x-6.4.0-swscale-bilinear-bgr24",
                "transport": "ffv1-yuv420p-nut",
            },
        }

    def provenance(self):
        return {"gpu_profile": self.hardware, "ffmpeg": self.ffmpeg_version,
                "ffprobe": self.ffprobe_version, "realcugan_threads": self.inference.threads}

    def inference_arguments(self, source, target, scale, *, raw_transport=False):
        status = self.gpu_status(*self.check_memory)
        LOG.info("推理前 GPU 显存与利用率：%s", status)
        if status["free"] < 4096:
            raise EnvironmentError(f"GPU 可用显存 {status['free']} MiB，低于 4096 MiB")
        for rel, expected in self.weights[scale].items():
            path = self.model_root / rel
            try:
                stamp = self.weight_stamp(path)
                if self.verified_weights.get(path) != stamp:
                    self.verify_local_weight(path, expected, stamp)
            except OSError as exc:
                raise EnvironmentError(f"无法核验本地模型：{path}") from exc
        args = [self.binary, "-i", source.absolute(), "-o", target.absolute(), "-p", "realcugan",
                "-s", scale, "--device", self.device, "--hwaccel", "none",
                "--realcugan-model", self.inference.model, "--realcugan-threads", self.inference.threads,
                "--realcugan-syncgap", self.inference.syncgap, "-c", "rawvideo" if raw_transport else "ffv1",
                "--pix-fmt", "yuv420p",
                "--no-copy-streams", "--gop-size", "1", "--max-b-frames", "0",
                "--thread-count", "1" if raw_transport else "2", "--no-progress", "--log-level", "debug"]
        if self.inference.noise != -1:
            args += ["--noise-level", self.inference.noise]
        return args, status

    def infer(self, source, target, scale):
        args, _ = self.inference_arguments(source, target, scale)
        result = subprocess.run(list(map(str, args)), env=self.env, cwd=self.model_root,
                                capture_output=True, check=False)
        self.check_inference(result.returncode, result.stdout + result.stderr, scale)

    @staticmethod
    def check_inference(returncode, diagnostics, scale):
        text = diagnostics.decode("utf-8", "replace")
        LOG.info("Video2X x%s (exit=%s)\n%s", scale, returncode, text)
        if returncode or re.search(
                r"\[(?:error|critical)\]|\bfailed\b|vk\w+.*(?:error|returned -\d+)"
                r"|fallback|llvmpipe|out of memory", text, re.I):
            raise EnvironmentError(f"Video2X x{scale} 失败：{text[-2500:]}")
