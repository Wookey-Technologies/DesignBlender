// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Numeric.h"
namespace SansarClothFit {
struct ClosestTriangle {
    Vec3 point;
    std::array<double, 3> bary{};
};
ClosestTriangle closestTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c);
ClosestTriangle closestArbitraryTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c);
struct Topology;
ClosestTriangle closestSurfaceTriangle(const Topology&, const Soa3&, uint32_t face, Vec3 p);
struct ClosestEdges {
    Vec3 a, b;
    double s = 0, t = 0;
};
ClosestEdges closestEdges(Vec3 a, Vec3 b, Vec3 c, Vec3 d);
ClosestEdges closestSurfaceEdges(Vec3 a, Vec3 b, Vec3 c, Vec3 d, bool arbitrary);
} // namespace SansarClothFit
