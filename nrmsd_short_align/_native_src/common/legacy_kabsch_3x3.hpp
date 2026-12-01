#pragma once

#include <cmath>

namespace nrmsd_short_align {
namespace geometry {
namespace common {

inline bool legacy_kabsch_rotation_from_covariance(
    const double covariance[3][3],
    double u[3][3]
) {
    int i, j = 0, m, m1, l, k;
    double d, h, g, cth, sth, sqrth, p, det;
    double a[3][3], b[3][3], r[3][3], e[3], rr[6], ss[6];
    const double sqrt3 = 1.73205080756888;
    const double tol = 0.01;
    const double epsilon = 0.00000001;
    const int ip2312[] = {1, 2, 0, 1};
    int a_failed = 0, b_failed = 0;

    r[0][0] = covariance[0][0];
    r[0][1] = covariance[0][1];
    r[0][2] = covariance[0][2];
    r[1][0] = covariance[1][0];
    r[1][1] = covariance[1][1];
    r[1][2] = covariance[1][2];
    r[2][0] = covariance[2][0];
    r[2][1] = covariance[2][1];
    r[2][2] = covariance[2][2];

    u[0][0] = 1.0; u[0][1] = 0.0; u[0][2] = 0.0;
    u[1][0] = 0.0; u[1][1] = 1.0; u[1][2] = 0.0;
    u[2][0] = 0.0; u[2][1] = 0.0; u[2][2] = 1.0;
    a[0][0] = 1.0; a[0][1] = 0.0; a[0][2] = 0.0;
    a[1][0] = 0.0; a[1][1] = 1.0; a[1][2] = 0.0;
    a[2][0] = 0.0; a[2][1] = 0.0; a[2][2] = 1.0;

    det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);

    rr[0] = r[0][0] * r[0][0] + r[1][0] * r[1][0]
        + r[2][0] * r[2][0];
    rr[1] = r[0][0] * r[0][1] + r[1][0] * r[1][1]
        + r[2][0] * r[2][1];
    rr[2] = r[0][1] * r[0][1] + r[1][1] * r[1][1]
        + r[2][1] * r[2][1];
    rr[3] = r[0][0] * r[0][2] + r[1][0] * r[1][2]
        + r[2][0] * r[2][2];
    rr[4] = r[0][1] * r[0][2] + r[1][1] * r[1][2]
        + r[2][1] * r[2][2];
    rr[5] = r[0][2] * r[0][2] + r[1][2] * r[1][2]
        + r[2][2] * r[2][2];

    const double spur = (rr[0] + rr[2] + rr[5]) / 3.0;
    const double cof = (((((rr[2] * rr[5] - rr[4] * rr[4])
        + rr[0] * rr[5]) - rr[3] * rr[3]) + rr[0] * rr[2])
        - rr[1] * rr[1]) / 3.0;
    det = det * det;
    e[0] = spur;
    e[1] = spur;
    e[2] = spur;

    if (spur > 0)
    {
        d = spur * spur;
        h = d - cof;
        g = (spur * cof - det) / 2.0 - spur * h;
        if (h > 0)
        {
            sqrth = sqrt(h);
            d = h * h * h - g * g;
            if (d < 0.0) d = 0.0;
            d = atan2(sqrt(d), -g) / 3.0;
            cth = sqrth * cos(d);
            sth = sqrth * sqrt3 * sin(d);
            e[0] = (spur + cth) + cth;
            e[1] = (spur - cth) + sth;
            e[2] = (spur - cth) - sth;

            for (l = 0; l < 3; l += 2)
            {
                d = e[l];
                ss[0] = (d - rr[2]) * (d - rr[5]) - rr[4] * rr[4];
                ss[1] = (d - rr[5]) * rr[1] + rr[3] * rr[4];
                ss[2] = (d - rr[0]) * (d - rr[5]) - rr[3] * rr[3];
                ss[3] = (d - rr[2]) * rr[3] + rr[1] * rr[4];
                ss[4] = (d - rr[0]) * rr[4] + rr[1] * rr[3];
                ss[5] = (d - rr[0]) * (d - rr[2]) - rr[1] * rr[1];
                for (i = 0; i < 6; i++)
                    if (fabs(ss[i]) <= epsilon) ss[i] = 0.0;

                if (fabs(ss[0]) >= fabs(ss[2]))
                {
                    j = 0;
                    if (fabs(ss[0]) < fabs(ss[5])) j = 2;
                }
                else if (fabs(ss[2]) >= fabs(ss[5])) j = 1;
                else j = 2;

                if (j == 0)
                {
                    a[0][l] = ss[0];
                    a[1][l] = ss[1];
                    a[2][l] = ss[3];
                }
                else if (j == 1)
                {
                    a[0][l] = ss[1];
                    a[1][l] = ss[2];
                    a[2][l] = ss[4];
                }
                else
                {
                    a[0][l] = ss[3];
                    a[1][l] = ss[4];
                    a[2][l] = ss[5];
                }
                d = 0.0;
                d += a[0][l] * a[0][l];
                d += a[1][l] * a[1][l];
                d += a[2][l] * a[2][l];
                if (d > epsilon) d = 1.0 / sqrt(d);
                else d = 0.0;
                a[0][l] *= d;
                a[1][l] *= d;
                a[2][l] *= d;
            }

            d = a[0][0] * a[0][2] + a[1][0] * a[1][2]
                + a[2][0] * a[2][2];
            if ((e[0] - e[1]) > (e[1] - e[2]))
            {
                m1 = 2;
                m = 0;
            }
            else
            {
                m1 = 0;
                m = 2;
            }
            p = 0;
            a[0][m1] -= d * a[0][m];
            p += a[0][m1] * a[0][m1];
            a[1][m1] -= d * a[1][m];
            p += a[1][m1] * a[1][m1];
            a[2][m1] -= d * a[2][m];
            p += a[2][m1] * a[2][m1];
            if (p <= tol)
            {
                p = 1.0;
                for (i = 0; i < 3; i++)
                {
                    if (p < fabs(a[i][m])) continue;
                    p = fabs(a[i][m]);
                    j = i;
                }
                k = ip2312[j];
                l = ip2312[j + 1];
                p = sqrt(a[k][m] * a[k][m] + a[l][m] * a[l][m]);
                if (p > tol)
                {
                    a[j][m1] = 0.0;
                    a[k][m1] = -a[l][m] / p;
                    a[l][m1] = a[k][m] / p;
                }
                else a_failed = 1;
            }
            else
            {
                p = 1.0 / sqrt(p);
                a[0][m1] *= p;
                a[1][m1] *= p;
                a[2][m1] *= p;
            }
            if (a_failed != 1)
            {
                a[0][1] = a[1][2] * a[2][0] - a[1][0] * a[2][2];
                a[1][1] = a[2][2] * a[0][0] - a[2][0] * a[0][2];
                a[2][1] = a[0][2] * a[1][0] - a[0][0] * a[1][2];
            }
        }

        if (a_failed != 1)
        {
            d = 0.0;
            b[0][0] = r[0][0] * a[0][0] + r[0][1] * a[1][0]
                + r[0][2] * a[2][0];
            d += b[0][0] * b[0][0];
            b[1][0] = r[1][0] * a[0][0] + r[1][1] * a[1][0]
                + r[1][2] * a[2][0];
            d += b[1][0] * b[1][0];
            b[2][0] = r[2][0] * a[0][0] + r[2][1] * a[1][0]
                + r[2][2] * a[2][0];
            d += b[2][0] * b[2][0];
            if (d > epsilon) d = 1.0 / sqrt(d);
            else d = 0.0;
            b[0][0] *= d; b[1][0] *= d; b[2][0] *= d;

            d = 0.0;
            b[0][1] = r[0][0] * a[0][1] + r[0][1] * a[1][1]
                + r[0][2] * a[2][1];
            d += b[0][1] * b[0][1];
            b[1][1] = r[1][0] * a[0][1] + r[1][1] * a[1][1]
                + r[1][2] * a[2][1];
            d += b[1][1] * b[1][1];
            b[2][1] = r[2][0] * a[0][1] + r[2][1] * a[1][1]
                + r[2][2] * a[2][1];
            d += b[2][1] * b[2][1];
            if (d > epsilon) d = 1.0 / sqrt(d);
            else d = 0.0;
            b[0][1] *= d; b[1][1] *= d; b[2][1] *= d;
            d = b[0][0] * b[0][1] + b[1][0] * b[1][1]
                + b[2][0] * b[2][1];
            p = 0.0;
            b[0][1] -= d * b[0][0];
            p += b[0][1] * b[0][1];
            b[1][1] -= d * b[1][0];
            p += b[1][1] * b[1][1];
            b[2][1] -= d * b[2][0];
            p += b[2][1] * b[2][1];
            if (p <= tol)
            {
                p = 1.0;
                for (i = 0; i < 3; i++)
                {
                    if (p < fabs(b[i][0])) continue;
                    p = fabs(b[i][0]);
                    j = i;
                }
                k = ip2312[j];
                l = ip2312[j + 1];
                p = sqrt(b[k][0] * b[k][0] + b[l][0] * b[l][0]);
                if (p > tol)
                {
                    b[j][1] = 0.0;
                    b[k][1] = -b[l][0] / p;
                    b[l][1] = b[k][0] / p;
                }
                else b_failed = 1;
            }
            else
            {
                p = 1.0 / sqrt(p);
                b[0][1] *= p;
                b[1][1] *= p;
                b[2][1] *= p;
            }
            if (b_failed != 1)
            {
                b[0][2] = b[1][0] * b[2][1] - b[1][1] * b[2][0];
                b[1][2] = b[2][0] * b[0][1] - b[2][1] * b[0][0];
                b[2][2] = b[0][0] * b[1][1] - b[0][1] * b[1][0];
                u[0][0] = b[0][0] * a[0][0] + b[0][1] * a[0][1]
                    + b[0][2] * a[0][2];
                u[0][1] = b[0][0] * a[1][0] + b[0][1] * a[1][1]
                    + b[0][2] * a[1][2];
                u[0][2] = b[0][0] * a[2][0] + b[0][1] * a[2][1]
                    + b[0][2] * a[2][2];
                u[1][0] = b[1][0] * a[0][0] + b[1][1] * a[0][1]
                    + b[1][2] * a[0][2];
                u[1][1] = b[1][0] * a[1][0] + b[1][1] * a[1][1]
                    + b[1][2] * a[1][2];
                u[1][2] = b[1][0] * a[2][0] + b[1][1] * a[2][1]
                    + b[1][2] * a[2][2];
                u[2][0] = b[2][0] * a[0][0] + b[2][1] * a[0][1]
                    + b[2][2] * a[0][2];
                u[2][1] = b[2][0] * a[1][0] + b[2][1] * a[1][1]
                    + b[2][2] * a[1][2];
                u[2][2] = b[2][0] * a[2][0] + b[2][1] * a[2][1]
                    + b[2][2] * a[2][2];
            }
        }
    }
    return true;
}

}  // namespace common
}  // namespace geometry
}  // namespace nrmsd_short_align
