// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/VbdScene.h"

namespace SansarClothFit {
void VbdScene::rebuildPointMasses()
{
    // Areas and material were cooked from fabric alone. Source indices survive
    // Fit, snapshots and both immediate and delayed seam welding.
    for (uint32_t m = 0; m < meshSources.size(); ++m)
    {
        const auto& added = meshSources[m].pointMasses;
        if (added.empty())
            continue;
        if (added.size() != particleMaps[m].originalToParticle.size())
            throw std::runtime_error("Hardware weight needs one mass for each cloth point.");
        for (uint32_t i = 0; i < added.size(); ++i)
        {
            if (!std::isfinite(added[i]) || added[i] < 0)
                throw std::runtime_error("Hardware weight must be finite and at least zero.");
            if (added[i] > 0)
                masses.at(particle(m, i)) += added[i];
        }
    }
}
}
