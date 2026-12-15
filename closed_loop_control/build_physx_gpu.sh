#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
: "${PHYSX_SDK:?Set PHYSX_SDK to the PhysX 5.9.2 SDK root}"
: "${CUDA_INCLUDE:?Set CUDA_INCLUDE to the directory containing cuda.h}"
libdir="$PHYSX_SDK/bin/linux.x86_64/checked"
build="$root/build/closed-loop"
source_file=physx_fixture.cpp
executable=physx-fixture-gpu
if [[ ${1:-} == --boom ]]; then
    source_file=physx_boom.cpp
    executable=physx-boom
fi
mkdir -p "$build"
"${CXX:-c++}" -std=c++17 -O2 -DNDEBUG -DPX_PHYSX_STATIC_LIB -DCLOSED_LOOP_PHYSX_GPU \
    -I"$PHYSX_SDK/include" -I"$CUDA_INCLUDE" "$root/reports/closed_loop_study/$source_file" \
    -L"$libdir" -Wl,-rpath,"$libdir" -Wl,--start-group -lPhysXExtensions_static_64 \
    -lPhysX_static_64 -lPhysXCommon_static_64 -lPhysXFoundation_static_64 \
    -lPhysXPvdSDK_static_64 -lPhysXCooking_static_64 -Wl,--end-group \
    -ldl -lpthread -o "$build/$executable"
