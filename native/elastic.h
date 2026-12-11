// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/Numeric.h"

namespace DesignBlender {
struct ElasticSegment {
    uint32_t mesh, a, b;
    double relaxed, stiffness;
};
struct ElasticNeighbor {
    uint32_t vertex;
    double relaxed, stiffness;
};
void elasticBlock(const SansarClothFit::Vec3& arm, double relaxed, double stiffness,
                  SansarClothFit::Vec3& force, SansarClothFit::Mat3& hessian);
}
