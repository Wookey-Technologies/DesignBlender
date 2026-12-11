// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/VbdScene.h"

namespace DesignBlender {
// Move free cloth in `to` so its straight path from `from` keeps clear of the
// prescribed cloth and of itself. This only proposes a path: the caller checks it.
void separateCarry(const SansarClothFit::VbdScene&, const SansarClothFit::Soa3& from, SansarClothFit::Soa3& to);
}
