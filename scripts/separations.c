/* Minimum distance between two elements in each normalized structure.
   A pair of site images counts once per frame. Periodic self-images count,
   the identical site with zero translation does not. Cell vectors are rows. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define WIDTH 119
#define BINS 8
#define FIELDS 4

typedef struct { double x, y, z; } V;
static inline V sub(V a, V b) {
    return (V){a.x-b.x, a.y-b.y, a.z-b.z};
}
static inline V plus(V a, V b, double k) {
    return (V){a.x+k*b.x, a.y+k*b.y, a.z+k*b.z};
}
static inline double dot(V a, V b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
static inline V cross(V a, V b) {
    return (V){a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
static inline V vector(const double *a) {
    return (V){a[0],a[1],a[2]};
}

typedef struct { V cell[3], dual[3]; double width[3]; int mask; } Basis;

static int lattice(Basis *b, const double *cell, const uint8_t *pbc) {
    b->mask = pbc[0]+2*pbc[1]+4*pbc[2];
    if (!b->mask) return 0;
    for (int i=0;i<3;++i) b->cell[i]=vector(cell+i*3);
    double volume=dot(b->cell[0], cross(b->cell[1], b->cell[2]));
    if (!isfinite(volume) || fabs(volume)<1e-12) return -2;
    for (int i=0;i<3;++i) {
        V a=cross(b->cell[(i+1)%3], b->cell[(i+2)%3]);
        V d={a.x/volume, a.y/volume, a.z/volume};
        b->dual[i]=d;
        b->width[i]=4.0*sqrt(dot(d,d))+1e-8;
        if (!isfinite(b->width[i]) || (pbc[i] && b->width[i]>32)) return -3;
    }
    return 0;
}

/* A candidate displacement r shorter than 4 angstrom satisfies
   |dot(r,dual[i])| <= 4*norm(dual[i]). The box contains all possible
   translations, including cells too skewed for simple fractional rounding. */
static inline int update(const Basis *b, V d, int self, double *best) {
    int lo[3]={0,0,0}, hi[3]={0,0,0};
    for (int axis=0;axis<3;++axis) if (b->mask & (1<<axis)) {
        double p=-dot(d,b->dual[axis]);
        if (!isfinite(p) || fabs(p)>1e8) return -4;
        lo[axis]=(int)ceil(p-b->width[axis]);
        hi[axis]=(int)floor(p+b->width[axis]);
        if (lo[axis]>hi[axis]) return 0;
    }
    for (int i=lo[0];i<=hi[0];++i) {
        V x=plus(d,b->cell[0],i);
        for (int j=lo[1];j<=hi[1];++j) {
            V y=plus(x,b->cell[1],j);
            for (int k=lo[2];k<=hi[2];++k) {
                if (self && !i && !j && !k) continue;
                V z=plus(y,b->cell[2],k);
                double t=dot(z,z);
                if (t<*best) *best=t;
            }
        }
    }
    return 0;
}

static int bin(double d2) {
    const double edges[]={0.25,1.,2.25,4.,6.25,9.,16.};
    for (int i=0;i<BINS-1;++i) if (d2<=edges[i]) return i;
    return BINS-1;
}

int separations(int rows, int atoms, const int32_t *offsets, const int16_t *z,
                const double *positions, const uint8_t *pbc, const double *cells,
                const uint8_t *flags, int64_t *counts) {
    if (rows<1 || offsets[0]!=0 || offsets[rows]!=atoms) return -1;
    double best[WIDTH*WIDTH];
    int seen[WIDTH]={0}, types[WIDTH];
    for (int r=0;r<rows;++r) {
        int start=offsets[r], end=offsets[r+1], n=0;
        if (start<0 || end<=start || end>atoms) return -1;
        Basis b;
        int ok=lattice(&b,cells+9*(size_t)r,pbc+3*(size_t)r);
        if (ok) return ok;
        for (int i=start;i<end;++i) {
            int a=z[i];
            if (a<1 || a>=WIDTH) return -5;
            if (!seen[a]++) types[n++]=a;
        }
        double image=17.;
        if (b.mask) {
            ok=update(&b,(V){0.,0.,0.},1,&image);
            if (ok) return ok;
        }
        for (int i=0;i<n;++i) for (int j=i;j<n;++j) {
            int a=types[i], c=types[j];
            best[a*WIDTH+c]=best[c*WIDTH+a]=(a==c ? image : 17.);
        }
        for (int i=start;i<end-1;++i) {
            V x=vector(positions+3*(size_t)i);
            int a=z[i];
            for (int j=i+1;j<end;++j) {
                int c=z[j];
                int id=(a<=c ? a*WIDTH+c : c*WIDTH+a);
                V d=sub(vector(positions+3*(size_t)j),x);
                if (!b.mask) {
                    double t=dot(d,d);
                    if (t<best[id]) best[id]=t;
                } else {
                    ok=update(&b,d,0,&best[id]);
                    if (ok) return ok;
                }
            }
        }
        for (int i=0;i<n;++i) for (int j=i;j<n;++j) {
            int a=types[i], c=types[j];
            if (a==c && !b.mask && seen[a]==1) continue;
            int id=(a<=c ? a*WIDTH+c : c*WIDTH+a);
            int k=bin(best[id]);
            int64_t *out=counts+(id*FIELDS)*BINS+k;
            out[0]+=1;
            for (int f=1;f<FIELDS;++f) out[BINS*f]+=flags[3*(size_t)r+f-1];
        }
        for (int i=0;i<n;++i) seen[types[i]]=0;
    }
    return 0;
}
