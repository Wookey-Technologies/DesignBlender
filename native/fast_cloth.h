// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/PlanarDat.h"

namespace DesignBlender {
// Limit feature vertices, rechecking neighbors whenever their moves change.
bool limitFastCloth(const SansarClothFit::Topology&, const SansarClothFit::Soa3&,
                   const SansarClothFit::Soa3&, std::vector<double>&,
                   double radius, const SansarClothFit::Soa3& reference, const SansarClothFit::Bvh&, const SansarClothFit::Soa3&,
                   const SansarClothFit::ContactExecutor&, uint32_t begin, uint32_t end);
}
