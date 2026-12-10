// SPDX-License-Identifier: Apache-2.0
// Scalar vector and affine math shared by the engine and the cloth solver.
#pragma once
#include <cmath>

namespace SansarClothFit {
struct Vec3 {
    double x = 0, y = 0, z = 0;
    bool operator==(const Vec3& b) const { return x==b.x && y==b.y && z==b.z; }
    double& operator[](unsigned i) { return i == 0 ? x : i == 1 ? y : z; }
    double operator[](unsigned i) const { return i == 0 ? x : i == 1 ? y : z; }
};
inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 operator-(Vec3 a) {
    return {-a.x, -a.y, -a.z};
}
inline Vec3 operator*(Vec3 a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
inline Vec3 operator*(double s, Vec3 a) {
    return a * s;
}
inline Vec3 operator/(Vec3 a, double s) {
    return a * (1 / s);
}
inline Vec3& operator+=(Vec3& a, Vec3 b) {
    a = a + b;
    return a;
}
inline double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(Vec3 a) {
    return std::sqrt(dot(a, a));
}
inline Vec3 unit(Vec3 a) {
    double l = length(a);
    return l > 1e-15 ? a / l : Vec3{};
}
inline bool finite(Vec3 a) {
    return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}
struct Mat3 {
    double a[3][3]{};
    static Mat3 identity(double s = 1) {
        Mat3 m;
        for (int i = 0; i < 3; ++i)
            m.a[i][i] = s;
        return m;
    }
    void addOuter(Vec3 u, Vec3 v, double s) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                a[i][j] += s * u[i] * v[j];
    }
};
inline Vec3 operator*(const Mat3& m, Vec3 v) {
    Vec3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i] += m.a[i][j] * v[j];
    return r;
}
// Character-space affine: [linear | translation], with column-vector points.
struct Affine {
    Mat3 linear = Mat3::identity();
    Vec3 translation{};
    Vec3 point(Vec3 p) const { return linear * p + translation; }
    bool operator==(const Affine& other) const {
        for (unsigned row = 0; row < 3; ++row) {
            for (unsigned col = 0; col < 3; ++col)
                if (linear.a[row][col] != other.linear.a[row][col]) return false;
            if (translation[row] != other.translation[row]) return false;
        }
        return true;
    }
};
inline Affine operator*(const Affine& lhs, const Affine& rhs) {
    Affine result{Mat3{}, lhs.point(rhs.translation)};
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned col = 0; col < 3; ++col)
            for (unsigned k = 0; k < 3; ++k)
                result.linear.a[row][col] += lhs.linear.a[row][k] * rhs.linear.a[k][col];
    return result;
}
} // namespace SansarClothFit
