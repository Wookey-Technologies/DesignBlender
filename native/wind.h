// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
struct WindSource
{
    SansarClothFit::Vec3 velocity; // m/s
    double gusts = 0; // 1: the speed swings by half, with eddies passing
    uint32_t seed = 0;
    SansarClothFit::Vec3 travel{}; // how far its eddies have blown since the start
};

// Air drag on each side of every triangle, from its speed against the wind.
class Wind
{
  public:
    std::vector<WindSource> sources;
    bool active() const
    {
        return std::any_of(sources.begin(), sources.end(), [](const WindSource& source) {
            return source.velocity.x != 0 || source.velocity.y != 0 || source.velocity.z != 0;
        });
    }
    SansarClothFit::Vec3 at(SansarClothFit::Vec3 point) const;
    unsigned substeps(double seconds);
    // Changes cloth speeds just before a step, so the solver needs no new force.
    void apply(SansarClothFit::VbdScene&, double seconds);
    void advance(double seconds);

  private:
    double time = 0;
    double remainder = 0; // fraction of a solve owed on the next call
    std::vector<SansarClothFit::Vec3> steady;
};
}
