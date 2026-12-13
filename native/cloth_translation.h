// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
SansarClothFit::Soa3 clothTranslation(const SansarClothFit::VbdScene&,
                                    const SansarClothFit::Soa3& guess,
                                    const SansarClothFit::Soa3& previous,
                                    const SansarClothFit::ContactBatch&, double dt,
                                    std::vector<uint8_t>* freeMotion = nullptr);
}
