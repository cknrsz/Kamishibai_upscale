#!/usr/bin/env bash
set -Eeuo pipefail

runtime="${1:-/content/video2x-runtime}"
url=https://github.com/k4yt3x/video2x/releases/download/6.4.0/Video2X-x86_64.AppImage
[[ "$(uname -m)" == x86_64 && "$(uname -s)" == Linux ]]
mkdir -p "$runtime"
runtime="$(cd -- "$runtime" && pwd)"
app="$runtime/video2x-6.4.0"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
elevate=()
if (( EUID != 0 )); then elevate=(sudo); fi
needed=()
for pkg in ca-certificates curl ffmpeg libvulkan1 vulkan-tools libgl1 libegl1; do
    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q '^install ok installed$'; then
        needed+=("$pkg")
    fi
done
if (( ${#needed[@]} )); then
    "${elevate[@]}" apt-get update -q
    "${elevate[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${needed[@]}"
fi

if [[ -x "$app/usr/bin/video2x" && -s "$app/.appimage-sha256" ]]; then
    echo "沿用已提取的 Video2X 6.4.0"
    if [[ -n "${VIDEO2X_APPIMAGE_SHA256:-}" ]]; then
        [[ "$(cat "$app/.appimage-sha256")" == "$VIDEO2X_APPIMAGE_SHA256" ]]
    fi
else
    if [[ -e "$app" ]]; then
        echo "安装目录不完整，请改用新的本地 runtime 路径：$app" >&2
        exit 1
    fi
    stage="$(mktemp -d "$runtime/.installer.XXXXXXXX")"
    trap 'rm -rf -- "$stage"' EXIT
    curl --fail --location --retry 3 --output "$stage/video2x.AppImage" "$url"
    hash="$(sha256sum "$stage/video2x.AppImage" | cut -d ' ' -f 1)"
    echo "官方 AppImage SHA-256 $hash"
    if [[ -n "${VIDEO2X_APPIMAGE_SHA256:-}" ]]; then
        [[ "$hash" == "$VIDEO2X_APPIMAGE_SHA256" ]]
    fi
    chmod u+x "$stage/video2x.AppImage"
    (cd -- "$stage" && ./video2x.AppImage --appimage-extract >/dev/null)
    test -x "$stage/squashfs-root/usr/bin/video2x"
    test -d "$stage/squashfs-root/usr/share/video2x/models/realcugan"
    printf '%s\n' "$hash" >"$stage/squashfs-root/.appimage-sha256"
    mv -T -- "$stage/squashfs-root" "$app"
fi

echo "Colab 依赖已准备。请运行 GPU 检查单元格。"
