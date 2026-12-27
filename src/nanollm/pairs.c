// Optional acceleration of features.pair_basis. Inputs are read-only contiguous arrays.
// Each site has four doubles (x,y,z,is_hydrogen). The output is [E,Fx,Fy,Fz,Tz] x 6.
#include <math.h>
#include <stddef.h>

static int valid(size_t n, const double *p) {
    if (!p && n) return 0;
    for (size_t i = 0; i < n; ++i, p += 4)
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
            (p[3] != 0. && p[3] != 1.)) return 0;
    return 1;
}

void pair_basis(size_t na, const double *a, size_t nb, const double *b,
                double cx, double cy, double *out) {
    // Preserve the void ABI. The Python caller checks every output for finiteness.
    if (!out) return;
    if (!isfinite(cx) || !isfinite(cy) || !valid(na, a) || !valid(nb, b)) {
        out[0] = NAN;
        return;
    }
    const double sigma[3] = {3.4, 3.025, 2.65};
    for (size_t i = 0; i < na; ++i, a += 4) {
        const double *q = b;
        for (size_t j = 0; j < nb; ++j, q += 4) {
            double dx = a[0]-q[0], dy = a[1]-q[1], dz = a[2]-q[2];
            double d2 = dx*dx + dy*dy + dz*dz;
            if (!(d2 > 0.) || !isfinite(d2)) {
                out[0] = NAN;
                return;
            }
            int k = (int)(a[3] + q[3]);
            double s = sigma[k];
            if (d2 >= 9*s*s) continue;
            double u = s*s/d2, v = u*u*u, sw = 1., grad = 0.;
            if (d2 > 2.16*2.16*s*s) {
                double r = sqrt(d2), t = (r-2.16*s)/(.84*s);
                sw = 1.-t*t*(3.-2.*t);
                grad = 6.*t*(1.-t)/(.84*s*r);
            }
            double moment = (a[0]-cx)*dy - (a[1]-cy)*dx;
            for (int m = 0; m < 2; ++m) {
                int col = 2*k + m;
                double value = m == 0 ? v : v*v;
                double scale = value * (6.*(1+m)*sw/d2+grad);
                out[col]      += value*sw;
                out[6 + col]  += scale*dx;
                out[12 + col] += scale*dy;
                out[18 + col] += scale*dz;
                out[24 + col] += scale*moment;
            }
        }
    }
}
