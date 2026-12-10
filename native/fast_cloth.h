// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/PlanarDat.h"

namespace DesignBlender {
// Extra path check when cloth leaves the ordinary contact query ball.
double fastClothFraction(const SansarClothFit::Topology&, const SansarClothFit::Soa3&,
                         const SansarClothFit::Soa3&, const std::vector<double>&,
                         const SansarClothFit::PreparedDat&, const SansarClothFit::Bvh&,
                         const SansarClothFit::ContactExecutor&);
}
