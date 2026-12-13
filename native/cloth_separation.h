// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
// Check cloth elements and intersections along the straight path.
bool validCarryPath(const SansarClothFit::VbdScene&, const SansarClothFit::Soa3& from, const SansarClothFit::Soa3& to);
// Keep one point on the outer side of a body face.
struct CarryPlane
{
    uint32_t vertex;
    SansarClothFit::Vec3 normal;
    double offset, clearance;
};
// Move free cloth in `to` so its straight path from `from` keeps clear of the
// prescribed cloth, of itself and of the planes. This only proposes a path: the caller checks it.
void separateCarry(const SansarClothFit::VbdScene&, const SansarClothFit::Soa3& from, SansarClothFit::Soa3& to,
                   const std::vector<CarryPlane>& planes = {});
}
