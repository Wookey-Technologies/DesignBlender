// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>

namespace DesignBlender {
inline uint32_t clothThreads(uint32_t points, uint32_t cores)
{
    const auto available = cores > 2 ? cores - 2 : 1u;
    const auto wanted = points < 32 ? 1u : points < 48 ? 2u : points < 64 ? 4u : points < 2048 ? 8u : 10u;
    return std::min(wanted, available);
}
} // namespace DesignBlender
