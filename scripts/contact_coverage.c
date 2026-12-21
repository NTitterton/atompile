/* Nearest two carbon images about each H, including triclinic cells.
 * Row vectors are in angstrom. Image shifts are integer multiples of cell rows.
 * Return integer microangstrom distances, rounded half up. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { double v[3]; } Vec;
typedef struct {
    int32_t index, shift[3], distance;
    Vec delta;
} Neighbor;

static inline double dot(Vec a, Vec b) {
    return a.v[0]*b.v[0] + a.v[1]*b.v[1] + a.v[2]*b.v[2];
}

static inline Vec cross(Vec a, Vec b) {
    return (Vec){{
        a.v[1]*b.v[2]-a.v[2]*b.v[1],
        a.v[2]*b.v[0]-a.v[0]*b.v[2],
        a.v[0]*b.v[1]-a.v[1]*b.v[0]}};
}

static inline int32_t units(double squared) {
    return (int32_t)floor(1e6 * sqrt(squared) + 0.5);
}

static inline void add(Neighbor *top, Vec delta, double radius2,
                       int32_t atom, int i, int j, int k) {
    double d2 = dot(delta,delta);
    if (d2 > radius2) return;
    int32_t d = units(d2);
    /* The outer loops already visit tied images in lexicographic order. */
    if (d >= top[2].distance) return;
    int place = (d < top[0].distance) ? 0 : (d < top[1].distance) ? 1 : 2;
    for (int slot=2;slot>place;--slot) top[slot]=top[slot-1];
    top[place]=(Neighbor){atom,{i,j,k},d,delta};
}

static int basis(Vec *cell, Vec *reciprocal, double *extent, double radius) {
    double volume=dot(cell[0],cross(cell[1],cell[2]));
    if (!isfinite(volume) || fabs(volume)<1e-12) return 1;
    for (int j=0;j<3;++j) {
        Vec vector=cross(cell[(j+1)%3],cell[(j+2)%3]);
        for (int k=0;k<3;++k) vector.v[k]/=volume;
        reciprocal[j]=vector;
        extent[j]=radius*sqrt(dot(vector,vector))+1e-9;
        if (!isfinite(extent[j]) || extent[j]>16) return 2;
    }
    return 0;
}

/* Result per H: row, H index, C1 and image (4), C2 and image (4), r1,r2,r12,r3.
 * An absent distance or atom index is -1. Third distance only for degeneracy. */
int carbon_pairs(int32_t rows, int32_t atoms, int32_t centers, double radius,
                 const int32_t *offsets, const int16_t *z, const double *pos,
                 const uint8_t *periodic, const double *cells, int32_t *result) {
    if (rows<=0 || offsets[0]!=0 || offsets[rows]!=atoms ||
        !(radius>0.0 && radius<=10.0)) return -1;
    int32_t count=0;
    for (int32_t r=0;r<rows;++r) {
        int32_t begin=offsets[r], end=offsets[r+1];
        if (begin<0 || end>atoms || begin>=end) return -2;
        int has_h=0;
        for (int32_t h=begin;h<end;++h) {
            if (z[h]==1) has_h=1;
            else if (z[h]!=6) return -3;
        }
        if (!has_h) continue;
        const uint8_t *pbc=periodic+3*(size_t)r;
        int periodic_frame=pbc[0]||pbc[1]||pbc[2];
        Vec cell[3], reciprocal[3];
        double halfwidth[3];
        if (periodic_frame) {
            for (int j=0;j<3;++j)
                for (int k=0;k<3;++k) cell[j].v[k]=cells[9*(size_t)r+3*j+k];
            if (basis(cell,reciprocal,halfwidth,radius)) return -4;
        }
        for (int32_t h=begin;h<end;++h) {
            if (z[h]!=1) continue;
            if (count>=centers) return -5;
            Neighbor top[3]={0};
            for (int k=0;k<3;++k) {
                top[k].distance=INT32_MAX;
                top[k].index=-1;
            }
            for (int32_t c=begin;c<end;++c) {
                if (z[c]!=6) continue;
                Vec delta;
                for (int k=0;k<3;++k)
                    delta.v[k]=pos[3*(size_t)c+k]-pos[3*(size_t)h+k];
                if (!periodic_frame) {
                    add(top,delta,radius*radius,c-begin,0,0,0);
                    continue;
                }
                /* For each periodic axis a, a point inside the search sphere
                 * has |dot(d, reciprocal[a]) + shift[a]| <= R*|reciprocal[a]|. */
                int lo[3]={0}, hi[3]={0}, skip=0;
                for (int k=0;k<3;++k) if (pbc[k]) {
                    double x=-dot(delta,reciprocal[k]);
                    if (!isfinite(x) || fabs(x)>1e8) return -6;
                    lo[k]=(int)ceil(x-halfwidth[k]);
                    hi[k]=(int)floor(x+halfwidth[k]);
                    if (lo[k]>hi[k]) { skip=1; break; }
                }
                if (skip) continue;
                for (int a=lo[0];a<=hi[0];++a)
                for (int b=lo[1];b<=hi[1];++b)
                for (int e=lo[2];e<=hi[2];++e) {
                    Vec v;
                    for (int k=0;k<3;++k)
                        v.v[k]=delta.v[k]+a*cell[0].v[k]+b*cell[1].v[k]+e*cell[2].v[k];
                    add(top,v,radius*radius,c-begin,a,b,e);
                }
            }
            int32_t *out=result+14*(size_t)count++;
            out[0]=r;out[1]=h-begin;
            for (int j=0;j<2;++j) {
                out[2+4*j]=top[j].index;
                for (int k=0;k<3;++k) out[3+4*j+k]=top[j].shift[k];
                out[10+j]=top[j].index<0 ? -1 : top[j].distance;
            }
            out[12]=-1;
            if (top[1].index>=0) {
                Vec v;
                for (int k=0;k<3;++k) v.v[k]=top[0].delta.v[k]-top[1].delta.v[k];
                out[12]=units(dot(v,v));
            }
            out[13]=(top[2].index<0) ? -1 : top[2].distance;
        }
    }
    return (count==centers) ? 0 : -7;
}
