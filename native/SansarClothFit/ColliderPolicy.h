// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace SansarClothFit {
enum class ColliderPolicy : uint32_t { LegacyRegistered, ArbitrarySurface };

// The element is the source rigged mesh. The face ID is its first source index
// slot, before LOD selection, mesh merging or collision facet filtering.
struct ColliderFaceSource {
    uint32_t element = 0, face = 0;
    uint32_t primitive = 0;
    bool hasSourceVertexIds = false;
    bool operator==(const ColliderFaceSource& other) const {
        return element == other.element && face == other.face &&
               primitive == other.primitive && hasSourceVertexIds == other.hasSourceVertexIds;
    }
};

// Explicit provenance for two render vertices on the same authored surface.
// Vertex indices address the corresponding submitted collider vertex buffer.
struct ColliderSeam {
    uint32_t first = 0, second = 0;
    bool operator==(const ColliderSeam& other) const {
        return first == other.first && second == other.second;
    }
};
} // namespace SansarClothFit
