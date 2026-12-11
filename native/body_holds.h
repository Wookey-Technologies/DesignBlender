// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
struct HeldBand
{
    std::vector<uint32_t> vertices;
    std::vector<double> stiffness;
    std::vector<SansarClothFit::Vec3> reference, across, targets;
    std::vector<uint8_t> anchored;
};

class BodyHolds
{
  public:
    std::vector<HeldBand> bands;
    void prepare(const SansarClothFit::VbdScene&);
    void apply(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);

  private:
    SansarClothFit::Bvh bodyTree;
    SansarClothFit::Vec3 nearest(const SansarClothFit::VbdScene&, SansarClothFit::Vec3, double clearance) const;
    SansarClothFit::Vec3 surface(const SansarClothFit::VbdScene&, SansarClothFit::Vec3,
                                SansarClothFit::Vec3, SansarClothFit::Vec3, double clearance) const;
};
}
