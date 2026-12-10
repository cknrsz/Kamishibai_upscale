"""Video2X 批处理的少量可调配置。"""

FFMPEG_COMMAND = "ffmpeg"
FFPROBE_COMMAND = "ffprobe"
NVIDIA_SMI_COMMAND = "nvidia-smi"

REALCUGAN_MODEL = "models-se"  # 可选：models-nose、models-pro、models-se
VIDEO_CODEC = "libx264"
PIXEL_FORMAT = "yuv420p"
CRF = 18
X264_PRESET = "slow"

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".m4v",
    ".avi",
    ".webm",
    ".ts",
}

# Video2X 6.4.0 在部分 MP4 输入上配合 B 帧会产生 PTS < DTS，导致封装失败。
# 默认关闭 B 帧以保证 MP4/MKV 都能稳定输出。
MAX_B_FRAMES = 0
REFERENCE_FRAMES = 4

# 仅 Colab 使用，编码与 Drive 提交各自运行。
COLAB_CHECKPOINT_INTERVAL_SECONDS = 10
