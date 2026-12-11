// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
struct PointSpring
{
    uint32_t vertex;
    double stiffness;
    SansarClothFit::Vec3 target;
};

struct ButtonSpring
{
    std::array<uint32_t, 3> a, b;
    std::array<double, 3> wa, wb;
    std::vector<PointSpring> left, right;
    double gap;
};

class PointHolds
{
  public:
    std::vector<PointSpring> pins;
    std::vector<PointSpring> base;
    std::vector<ButtonSpring> buttons;
    void clear(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand);
    void apply(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);

  private:
    std::vector<uint32_t> previous;
    void refresh(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);
};
}
