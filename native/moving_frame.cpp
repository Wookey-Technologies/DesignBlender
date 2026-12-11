// SPDX-License-Identifier: Apache-2.0
#include <array>
#include "moving_frame.h"
#include <Eigen/Dense>

namespace DesignBlender {
namespace cf = SansarClothFit;
cf::Affine movingFrame(const std::vector<cf::Vec3>& before, const std::vector<cf::Vec3>& after,
                       const std::vector<double>& weights)
{
    cf::Vec3 a{}, b{};
    double total = 0;
    for (size_t i = 0; i < before.size(); ++i)
    {
        a += before[i] * weights[i];
        b += after[i] * weights[i];
        total += weights[i];
    }
    if (total == 0)
        return {};
    a = a / total;
    b = b / total;
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < before.size(); ++i)
    {
        const auto p = before[i] - a, q = after[i] - b;
        covariance += weights[i] * Eigen::Vector3d(q.x, q.y, q.z) * Eigen::Vector3d(p.x, p.y, p.z).transpose();
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d sign = Eigen::Matrix3d::Identity();
    sign(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;
    const Eigen::Matrix3d rotation = svd.matrixU() * sign * svd.matrixV().transpose();
    cf::Affine result;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            result.linear.a[i][j] = rotation(i, j);
    result.translation = b - result.linear * a;
    return result;
}

cf::Vec3 triangleOffset(const std::array<cf::Vec3, 3>& a, const std::array<cf::Vec3, 3>& b, cf::Vec3 offset)
{
    const auto u = cf::unit(a[1] - a[0]), n = cf::unit(cf::cross(a[1] - a[0], a[2] - a[0]));
    const auto v = cf::unit(b[1] - b[0]), m = cf::unit(cf::cross(b[1] - b[0], b[2] - b[0]));
    return v * cf::dot(u, offset) + cf::cross(m, v) * cf::dot(cf::cross(n, u), offset) + m * cf::dot(n, offset);
}
}
