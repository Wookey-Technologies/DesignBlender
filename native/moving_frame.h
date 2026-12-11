// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/Affine.h"
#include <array>
#include <vector>

namespace DesignBlender {
SansarClothFit::Affine movingFrame(const std::vector<SansarClothFit::Vec3>&,
                                  const std::vector<SansarClothFit::Vec3>&,
                                  const std::vector<double>&);
SansarClothFit::Vec3 triangleOffset(const std::array<SansarClothFit::Vec3, 3>&,
                                  const std::array<SansarClothFit::Vec3, 3>&,
                                  SansarClothFit::Vec3);
}
