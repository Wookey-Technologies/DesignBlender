// SPDX-License-Identifier: Apache-2.0
#include "elastic.h"
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

void elasticBlock(const cf::Vec3& arm, double relaxed, double stiffness,
                  cf::Vec3& force, cf::Mat3& hessian)
{
    const double distance = cf::length(arm);
    if (distance <= relaxed)
        return;
    const auto direction = arm / distance;
    const double tangent = stiffness * (1 - relaxed / distance);
    force += direction * (stiffness * (distance - relaxed));
    for (unsigned k = 0; k < 3; ++k)
        hessian.a[k][k] += tangent;
    hessian.addOuter(direction, direction, stiffness - tangent);
}
}

namespace SansarClothFit {
void VbdScene::cookElastics()
{
    elasticNeighbors.clear();
    if (elasticSegments.empty())
        return;
    elasticNeighbors.resize(positions.size());
    for (const auto& spring : elasticSegments)
    {
        const auto a = particle(spring.mesh, spring.a), b = particle(spring.mesh, spring.b);
        if (a == b)
            continue;
        elasticNeighbors[a].push_back({b, spring.relaxed * elasticRestScale, spring.stiffness / elasticRestScale});
        elasticNeighbors[b].push_back({a, spring.relaxed * elasticRestScale, spring.stiffness / elasticRestScale});
    }
}

void VbdScene::elasticBlock(uint32_t v, Vec3& force, Mat3& hessian) const
{
    if (elasticNeighbors.empty())
        return;
    for (const auto& spring : elasticNeighbors[v])
        DesignBlender::elasticBlock(positions.get(spring.vertex) - positions.get(v),
                                    spring.relaxed, spring.stiffness, force, hessian);
}

double VbdScene::elasticEnergy(const Soa3& x) const
{
    double energy = 0;
    for (uint32_t a = 0; a < elasticNeighbors.size(); ++a)
        for (const auto& spring : elasticNeighbors[a])
            if (a < spring.vertex)
            {
                const double extension = std::max(0., length(x.get(a) - x.get(spring.vertex)) - spring.relaxed);
                energy += .5 * spring.stiffness * extension * extension;
            }
    return energy;
}
}
