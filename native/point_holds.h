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

// Both ends on cloth, or b on the body: vertices counted through every body.
struct Tack
{
    std::array<uint32_t, 3> a, b;
    std::array<double, 3> wa, wb;
    std::vector<PointSpring> left, right;
    double length; // beyond touching
    bool body;
    int side = 0; // of b's cloth that a comes down on: front 1, back -1; 0: straight there
    double reach = std::numeric_limits<double>::infinity(); // allowed now; closes to the length
};

class PointHolds
{
  public:
    std::vector<Tack> tacks;
    bool joined() const { return !buttons.empty() || !tacks.empty(); }
    std::vector<PointSpring> pins;
    std::vector<PointSpring> base;
    std::vector<ButtonSpring> buttons;
    void clear(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand);
    void apply(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);

  private:
    std::vector<uint32_t> previous;
    using Pull = std::function<void(const PointSpring&, SansarClothFit::Vec3 target, bool cloth)>;
    void shorten(const SansarClothFit::VbdScene&, uint32_t mesh, double seconds);
    void pull(const SansarClothFit::VbdScene&, uint32_t mesh, const Pull&) const;
    void refresh(SansarClothFit::VbdScene&, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds);
};
}
