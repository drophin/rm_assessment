#!/usr/bin/env bash
# 启动 Daedalus（ROS2 feature）
set -euo pipefail

DAEDALUS_DIR="/home/decade/Daedalus"
export PATH="$HOME/.cargo/bin:$PATH"

cd "$DAEDALUS_DIR"
# ROS 的 setup.bash 引用了未定义变量，与 set -u 不兼容
set +u
source /opt/ros/jazzy/setup.bash
source "$DAEDALUS_DIR/install_rm_interfaces/setup.bash"
set -u

# 这台机器的 AMD 独显被 udev 规则锁在最低频率（power_dpm_force_performance_level=low），
# Intel 核显反而快得多。没有 Intel 适配器时 wgpu 会自动回退到默认显卡。
export WGPU_ADAPTER_NAME="${DAEDALUS_WGPU_ADAPTER:-Intel}"

# Bevy 的 dynamic_linking 需要 Bevy 与 Rust std 的动态库路径
export LD_LIBRARY_PATH="$DAEDALUS_DIR/target/release/deps:$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/lib:${LD_LIBRARY_PATH:-}"
# 直接运行二进制时，Bevy 默认到 target/release/assets 找资源，这里指回仓库根目录
export BEVY_ASSET_ROOT="$DAEDALUS_DIR"

exec "$DAEDALUS_DIR/target/release/daedalus" "$@"
