// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SansarClothFit/Numeric.h"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

namespace DesignBlender {
// Unlike a coordinate-wise bound, this positive shift survives scene rotation.
inline SansarClothFit::Mat3 bandHessian(SansarClothFit::Mat3 h)
{
    Eigen::Matrix3d matrix;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            matrix(i,j) = h.a[i][j];
    if (Eigen::LLT<Eigen::Matrix3d>(matrix).info() == Eigen::Success)
        return h;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum;
    spectrum.computeDirect(matrix, Eigen::EigenvaluesOnly);
    const double floor = std::max(1e-8, spectrum.eigenvalues().cwiseAbs().maxCoeff() * 1e-6);
    const double shift = std::max(0., floor - spectrum.eigenvalues().minCoeff());
    for (unsigned i = 0; i < 3; ++i)
        h.a[i][i] += shift;
    return h;
}
}
