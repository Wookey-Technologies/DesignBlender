// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
struct HeldBand
{
    std::vector<uint32_t> vertices;
    std::vector<double> stiffness, heights;
    std::vector<SansarClothFit::Vec3> targets;
    bool anchored = false;
};

class BodyHolds
{
  public:
    std::vector<HeldBand> bands;
    void prepare(const SansarClothFit::VbdScene&);
    void apply(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);

  private:
    SansarClothFit::Bvh bodyTree;
    SansarClothFit::Vec3 surface(const SansarClothFit::VbdScene&, SansarClothFit::Vec3, double clearance) const;
};
}
