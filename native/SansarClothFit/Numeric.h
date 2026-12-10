// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Sansar. Scalar oracle profile: binary64, finite inputs,
// no reassociation, no contraction. HLSL ports must gate changed precision.
#pragma once
#include "Affine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace SansarClothFit {
constexpr double separationEpsilon = 1e-9; // SI metres
constexpr uint32_t invalidId = UINT32_MAX;
// Reserved sentinel and bounded buffers: reject before narrowing or prefix sums.
inline uint32_t checkedIndex(size_t n) {
    if (n >= invalidId) throw std::runtime_error("32-bit index budget exceeded");
    return static_cast<uint32_t>(n);
}
constexpr uint32_t sceneVertexBudget=1000000, sceneFaceBudget=2000000, sceneEdgeBudget=3000000;
constexpr uint32_t reverseEntryBudget=12000000;
inline uint32_t checkedBudget(size_t n,uint32_t budget) {
    auto count=checkedIndex(n);
    if(count>budget)throw std::runtime_error("preview buffer budget exceeded");
    return count;
}
inline Vec3 solvePositive(Mat3 m, Vec3 b, bool preserveSpd = false) {
    // Deterministic modified local Newton block. Shift indefinite StVK blocks;
    // no shared factorization state, no upstream framework dependency.
    // Preserve an already SPD block, including rotated anisotropic blocks.
    auto cholesky=[](const Mat3& matrix,double l[3][3]) {
        for(int i=0;i<3;++i)for(int j=0;j<=i;++j){double s=matrix.a[i][j];
            for(int k=0;k<j;++k)s-=l[i][k]*l[j][k];
            if(i==j){if(!(s>0&&std::isfinite(s)))return false;l[i][j]=std::sqrt(s);}
            else l[i][j]=s/l[j][j];}return true;};
    double l[3][3]{};
    if(!preserveSpd||!cholesky(m,l)) {
    double lower = 1e100;
    for (int i = 0; i < 3; ++i) {
        double s = 0;
        for (int j = 0; j < 3; ++j)
            if (i != j)
                s += std::abs(m.a[i][j]);
        lower = std::min(lower, m.a[i][i] - s);
    }
    if (lower < 1e-8)
        for (int i = 0; i < 3; ++i)
            m.a[i][i] += 1e-8 - lower;
    for(auto& row:l)for(auto& value:row)value=0;
    if(!cholesky(m,l))throw std::runtime_error("modified block is not SPD");
    }
    Vec3 y, r;
    for (int i = 0; i < 3; ++i) {
        double s = b[i];
        for (int j = 0; j < i; ++j)
            s -= l[i][j] * y[j];
        y[i] = s / l[i][i];
    }
    for (int i = 2; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < 3; ++j)
            s -= l[j][i] * r[j];
        r[i] = s / l[i][i];
    }
    if (!finite(r))
        throw std::runtime_error("nonfinite local Newton step");
    return r;
}
struct Soa3 {
    std::vector<double> x, y, z;
    size_t size() const { return x.size(); }
    void validate(size_t expected) const {
        if (x.size()!=expected || y.size()!=expected || z.size()!=expected)
            throw std::runtime_error("SoA component/vertex count mismatch");
    }
    Vec3 get(uint32_t i) const { return {x[i], y[i], z[i]}; }
    void set(uint32_t i, Vec3 p) {
        x[i] = p.x;
        y[i] = p.y;
        z[i] = p.z;
    }
    void push(Vec3 p) {
        x.push_back(p.x);
        y.push_back(p.y);
        z.push_back(p.z);
    }
    void resize(size_t n) {
        x.resize(n);
        y.resize(n);
        z.resize(n);
    }
};
struct Csr {
    std::vector<uint32_t> offsets, ids;
};
inline Csr makeCsr(uint32_t count, std::vector<std::pair<uint32_t, uint32_t>> pairs) {
    checkedBudget(pairs.size(),reverseEntryBudget);
    checkedIndex(size_t(count)+1);
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    Csr r;
    r.offsets.assign(size_t(count) + 1, 0);
    for (auto p : pairs) {
        if (p.first >= count)
            throw std::runtime_error("CSR key outside range");
        ++r.offsets[p.first + 1];
        r.ids.push_back(p.second);
    }
    for (uint32_t i = 0; i < count; ++i)
        r.offsets[i + 1] += r.offsets[i];
    return r;
}
} // namespace SansarClothFit
