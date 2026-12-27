// Public entry point for new builds. Keep the published numerical kernel intact.
// The forward declaration gives the included definition internal linkage (C11 6.2.2).
static int screened_contacts(int, const double *, int, const double *, int,
                             const double *, double, double *);
#define contacts screened_contacts
#include "contact.c"
#undef contacts

static int valid_sites(int n, const double *p) {
    if (!p || n <= 0 || n >= 1000000) return 0;
    for (int i = 0; i < n; ++i, p += 4) {
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
            (p[3] != 0. && p[3] != 1.)) return 0;
    }
    return 1;
}

// The caller provides arrays of na, nb and n rows of 4 doubles and n output
// rows of 8 doubles. Check every site and pose before indexing a bin or species.
int contacts(int na, const double *a, int nb, const double *b, int n,
             const double *pose, double factor, double *out) {
    if (!out || !pose || n <= 0 || n >= 100000000 ||
        !(factor >= 0.95 && factor <= 1.05) ||
        !valid_sites(na, a) || !valid_sites(nb, b)) return 1;
    for (int i = 0; i < n; ++i) {
        const double *p = pose + 4*i;
        for (int j = 0; j < 4; ++j)
            if (!isfinite(p[j]) || fabs(p[j]) > 1e5) return 1;
        if (p[2] <= 0.) return 1;
    }
    return screened_contacts(na, a, nb, b, n, pose, factor, out);
}
