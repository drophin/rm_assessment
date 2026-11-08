#!/usr/bin/env bash
# 编译 Daedalus（ROS2 feature）
# 首次使用前需要先编译 rm_interfaces（见脚本内的 colcon 命令）
set -euo pipefail

DAEDALUS_DIR="/home/decade/Daedalus"
export PATH="$HOME/.cargo/bin:$PATH"

cd "$DAEDALUS_DIR"
source /opt/ros/jazzy/setup.bash

# r2r 通过 AMENT_PREFIX_PATH 查找 rm_interfaces，找不到就编译不过
if [ ! -f "$DAEDALUS_DIR/install_rm_interfaces/setup.bash" ]; then
    colcon build \
        --base-paths rm_interfaces \
        --build-base build_rm_interfaces \
        --install-base install_rm_interfaces \
        --packages-select rm_interfaces
fi
source "$DAEDALUS_DIR/install_rm_interfaces/setup.bash"

# 本机没有 clang 内置头文件，bindgen 需要显式指向 GCC 的头文件目录
export LIBCLANG_PATH=/usr/lib/llvm-18/lib
export BINDGEN_EXTRA_CLANG_ARGS="-I/usr/lib/gcc/x86_64-linux-gnu/13/include -I/usr/include/x86_64-linux-gnu -I/usr/include"

cargo build --release --no-default-features --features ros2
