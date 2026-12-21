/* Cheap prescreen for independently reconstructing the closest bin with ASE.
   Use a generous box and leave the 0.5 angstrom boundary to the final reader. */
#include "separations.c"

int close_pairs(int n, int atoms, const int32_t *offsets, const double *positions,
                const uint8_t *pbc, const double *cells, uint8_t *out) {
    if (n<=0 || offsets[0]!=0 || offsets[n]!=atoms) return -1;
    for (int r=0;r<n;++r) {
        int s=offsets[r], t=offsets[r+1];
        if (s<0 || t<=s || t>atoms) return -1;
        Basis b;
        int ok=lattice(&b,cells+9*(size_t)r,pbc+3*(size_t)r);
        if (ok) return ok;
        double best=1.;
        const double limit=0.500001*0.500001;
        if (b.mask) {
            for (int k=0;k<3;++k) b.width[k]=b.width[k]*0.12500025+1e-8;
            ok=update(&b,(V){0.,0.,0.},1,&best);
            if (ok) return ok;
        }
        for (int i=s;i<t-1 && best>limit;++i) {
            V x=vector(positions+3*(size_t)i);
            for (int j=i+1;j<t && best>limit;++j) {
                V d=sub(vector(positions+3*(size_t)j),x);
                if (b.mask) {
                    ok=update(&b,d,0,&best);
                    if (ok) return ok;
                } else {
                    double sq=dot(d,d);
                    if (sq<best) best=sq;
                }
            }
        }
        out[r]=best<=limit;
    }
    return 0;
}
