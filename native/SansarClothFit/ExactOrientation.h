// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace quality::orientation {
inline int sign(double x) { return (x > 0) - (x < 0); }
inline bool safeFactor(double x) {
    return x == 0 || (std::abs(x) >= 1e-90 && std::abs(x) <= 1e90);
}

inline int coordinateUnit(double value) {
    if(value==0)return std::numeric_limits<int>::max();
    int exponent;
    std::frexp(value,&exponent);
    return exponent-53;
}

// Each axis gets its own common power of two. Scaling a column by a
// positive power of two preserves the orientation sign and keeps the
// exact integers small for coordinates of similar magnitude.
struct Integer {
    std::vector<uint32_t> words;
    int sign = 0;

    Integer() = default;
    Integer(double value,int unit) {
        if (value == 0) return;
        int exponent;
        const double fraction = std::frexp(std::abs(value), &exponent);
        const auto mantissa = static_cast<uint64_t>(std::ldexp(fraction, 53));
        const int shift = exponent-53-unit;
        words.resize(shift / 32);
        const unsigned remainder = shift % 32;
        words.push_back(uint32_t(mantissa << remainder));
        words.push_back(uint32_t(mantissa >> (32 - remainder)));
        if (remainder) words.push_back(uint32_t(mantissa >> (64 - remainder)));
        sign = orientation::sign(value);
        trim();
    }

    void trim() {
        while (!words.empty() && words.back() == 0) words.pop_back();
        if (words.empty()) sign = 0;
    }

    uint32_t word(size_t i) const { return i < words.size() ? words[i] : 0; }
};

inline int compareMagnitude(const Integer& a, const Integer& b) {
    if (a.words.size() != b.words.size()) return a.words.size() < b.words.size() ? -1 : 1;
    for (size_t i = a.words.size(); i-- > 0;)
        if (a.words[i] != b.words[i]) return a.words[i] < b.words[i] ? -1 : 1;
    return 0;
}

inline Integer operator+(const Integer& a, const Integer& b) {
    if (!a.sign) return b;
    if (!b.sign) return a;
    Integer result;
    if (a.sign == b.sign) {
        result.sign = a.sign;
        uint64_t carry = 0;
        for (size_t i = 0; i < std::max(a.words.size(), b.words.size()); ++i) {
            const uint64_t sum = uint64_t(a.word(i)) + b.word(i) + carry;
            result.words.push_back(uint32_t(sum));
            carry = sum >> 32;
        }
        if (carry) result.words.push_back(uint32_t(carry));
        return result;
    }
    const int order = compareMagnitude(a, b);
    if (!order) return result;
    const auto& high = order > 0 ? a : b;
    const auto& low = order > 0 ? b : a;
    result.sign = high.sign;
    uint64_t borrow = 0;
    for (size_t i = 0; i < high.words.size(); ++i) {
        const uint64_t difference = uint64_t(high.words[i]) - low.word(i) - borrow;
        result.words.push_back(uint32_t(difference));
        borrow = difference >> 63;
    }
    result.trim();
    return result;
}

inline Integer operator-(const Integer& a, Integer b) {
    b.sign = -b.sign;
    return a + b;
}

inline Integer operator*(const Integer& a, const Integer& b) {
    Integer result;
    if (!a.sign || !b.sign) return result;
    result.sign = a.sign * b.sign;
    result.words.resize(a.words.size() + b.words.size());
    for (size_t i = 0; i < a.words.size(); ++i) {
        if (!a.words[i]) continue;
        uint64_t carry = 0;
        for (size_t j = 0; j < b.words.size(); ++j) {
            const uint64_t product = uint64_t(a.words[i]) * b.words[j] + result.words[i+j] + carry;
            result.words[i+j] = uint32_t(product);
            carry = product >> 32;
        }
        result.words[i+b.words.size()] = uint32_t(carry);
    }
    result.trim();
    return result;
}

template<class Point>
int projected(const Point& a, const Point& b, const Point& c, int x, int y) {
    const double ux = b[x]-a[x], uy = b[y]-a[y], vx = c[x]-a[x], vy = c[y]-a[y];
    const double p = ux*vy, q = uy*vx;
    const double determinant = p-q;
    const double bound = 8*std::numeric_limits<double>::epsilon()*(std::abs(p)+std::abs(q));
    if (safeFactor(ux) && safeFactor(uy) && safeFactor(vx) && safeFactor(vy) &&
        std::abs(determinant) > bound &&
        std::abs(determinant) >= std::numeric_limits<double>::min()/std::numeric_limits<double>::epsilon())
        return sign(determinant);
    if ((ux == 0 || vy == 0) && (uy == 0 || vx == 0)) return 0;
    const int xUnit=std::min({coordinateUnit(a[x]),coordinateUnit(b[x]),coordinateUnit(c[x])});
    const int yUnit=std::min({coordinateUnit(a[y]),coordinateUnit(b[y]),coordinateUnit(c[y])});
    const Integer ax(a[x],xUnit), ay(a[y],yUnit);
    return ((Integer(b[x],xUnit)-ax)*(Integer(c[y],yUnit)-ay) -
            (Integer(b[y],yUnit)-ay)*(Integer(c[x],xUnit)-ax)).sign;
}

template<class Point>
int spatial(const Point& a, const Point& b, const Point& c, const Point& d) {
    const auto u = b-a, v = c-a, w = d-a;
    const double p = u[0]*v[1], q = u[1]*v[0], r = u[1]*v[2];
    const double s = u[2]*v[1], t = u[2]*v[0], z = u[0]*v[2];
    const double determinant = (p-q)*w[2] + (r-s)*w[0] + (t-z)*w[1];
    const double permanent = (std::abs(p)+std::abs(q))*std::abs(w[2]) +
        (std::abs(r)+std::abs(s))*std::abs(w[0]) + (std::abs(t)+std::abs(z))*std::abs(w[1]);
    const double bound = 16*std::numeric_limits<double>::epsilon()*permanent;
    if (std::abs(determinant) > bound &&
        safeFactor(u[0]) && safeFactor(u[1]) && safeFactor(u[2]) &&
        safeFactor(v[0]) && safeFactor(v[1]) && safeFactor(v[2]) &&
        safeFactor(w[0]) && safeFactor(w[1]) && safeFactor(w[2]) &&
        std::abs(determinant) >= std::numeric_limits<double>::min()/std::numeric_limits<double>::epsilon())
        return sign(determinant);
    const auto equals=[&](const Point& p) { return d[0]==p[0] && d[1]==p[1] && d[2]==p[2]; };
    if (equals(a) || equals(b) || equals(c)) return 0;
    if ((a[0]==b[0] && a[0]==c[0] && a[0]==d[0]) ||
        (a[1]==b[1] && a[1]==c[1] && a[1]==d[1]) ||
        (a[2]==b[2] && a[2]==c[2] && a[2]==d[2])) return 0;
    std::array<Integer,3> eu, ev, ew;
    for (int i=0; i<3; ++i) {
        const int unit=std::min({coordinateUnit(a[i]),coordinateUnit(b[i]),
                                coordinateUnit(c[i]),coordinateUnit(d[i])});
        const Integer base(a[i],unit);
        eu[i]=Integer(b[i],unit)-base;
        ev[i]=Integer(c[i],unit)-base;
        ew[i]=Integer(d[i],unit)-base;
    }
    return ((eu[0]*ev[1]-eu[1]*ev[0])*ew[2] +
            (eu[1]*ev[2]-eu[2]*ev[1])*ew[0] +
            (eu[2]*ev[0]-eu[0]*ev[2])*ew[1]).sign;
}
} // namespace quality::orientation
