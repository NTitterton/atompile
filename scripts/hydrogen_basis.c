/* Force basis for the Carbon H study. Reuse the verified reciprocal-cell bounds. */
#include "contact_coverage.c"

#define CHANNELS 134
#define CUTOFF 3.95
#define LIMIT 2048

typedef struct { Vec d; int z; double d2; } Site;
typedef struct { double v[3], d[3]; } Leg;

static inline Vec diff(Vec x, Vec y) {
    return (Vec){{x.v[0]-y.v[0],x.v[1]-y.v[1],x.v[2]-y.v[2]}};
}

static inline Vec times(Vec x, double t) {
    return (Vec){{x.v[0]*t,x.v[1]*t,x.v[2]*t}};
}

static inline Leg leg(double r,int cc) {
    const double m=cc?1.5:1.10, s=cc?0.40:0.45;
    const double a=cc?1.60:1.18, b=cc?2.05:1.90;
    double t=(r-m)/s, x=fmax(0.,fmin(1.,(r-a)/(b-a)));
    double h=1.-x;
    double w=h*h*h*(1.+3.*x+6.*x*x), d=-30.*x*x*h*h/(b-a);
    return (Leg){{w,w*t,w*t*t},{d,d*t+w/s,t*(d*t+2.*w/s)}};
}

static inline void pair_force(Vec d, double sq, int offset, double *out) {
    const double r=sqrt(sq);
    double q=(r-0.4)/0.09;
    int base=(int)floor(q);
    for (int i=base-1;i<=base+2;++i) {
        if (i<0||i>=25) continue;
        double x=fabs(q-i), y=2.-x;
        if (x>=2.) continue;
        double magnitude=x<1. ? (2./3.-x*x+0.5*x*x*x) : y*y*y/6.;
        for (int k=0;k<3;++k) out[CHANNELS*k+offset+i]-=magnitude*d.v[k]/r;
    }
}

/* Middle = tagged H is the common vertex. Otherwise x points to the tagged H.
 * In H-C-H both endpoint orders represent the same interaction. When two
 * images of the same H occur, both endpoint derivatives contribute in the sum. */
static inline void three(Vec x, Vec y, int middle, int cc, double *out) {
    double a=sqrt(dot(x,x)), b=sqrt(dot(y,y));
    Vec u=times(x,1./a), v=times(y,1./b);
    double z=dot(u,v);
    double p[4]={1.,z,(3.*z*z-1.)/2.,(5.*z*z*z-3.*z)/2.};
    double dp[4]={0.,1.,3.*z,(15.*z*z-3.)/2.};
    Leg f=leg(a,0),g=leg(b,cc);
    Vec bend;
    for (int k=0;k<3;++k) {
        double dx=(v.v[k]-z*u.v[k])/a;
        bend.v[k]=middle ? dx+(u.v[k]-z*v.v[k])/b : -dx;
    }
    int channel=middle ? 50 : (cc ? 98 : 74);
    for (int i=0;i<3;++i) for (int j=(cc?0:i);j<3;++j) {
        double s=f.v[i]*g.v[j], da=f.d[i]*g.v[j], db=f.v[i]*g.d[j];
        if (!cc&&i!=j) {
            s=0.5*(s+f.v[j]*g.v[i]);
            da=0.5*(da+f.d[j]*g.v[i]);
            db=0.5*(db+f.v[j]*g.d[i]);
        }
        for (int k=0;k<3;++k) {
            double along=middle ? u.v[k]*da+v.v[k]*db : -u.v[k]*da;
            double cross_term=bend.v[k]*s;
            double *q=out+CHANNELS*k+channel;
            for (int l=0;l<4;++l) q[l]+=along*p[l]+cross_term*dp[l];
        }
        channel+=4;
    }
}

static inline int store_site(Site *sites,int *n,Vec d,int z,double *out) {
    double sq=dot(d,d);
    if (sq>CUTOFF*CUTOFF) return 0;
    if (sq<1.e-20 || *n>=LIMIT) return 1;
    sites[(*n)++]=(Site){d,z,sq};
    if (sq<2.74*2.74) pair_force(d,sq,z==6?0:25,out);
    return 0;
}

/* Each row is one full periodic frame. Output is zero-initialized by the caller
 * with dimensions [number of hydrogen sites, 3, 134], in original atom order. */
int hydrogen_basis(int32_t rows, int32_t atoms, int32_t centers, int32_t width,
                   const int32_t *offsets,const int16_t *z,const double *pos,
                   const uint8_t *periodic,const double *cells,double *design) {
    if (rows<=0 || offsets[0]!=0 || offsets[rows]!=atoms || width!=CHANNELS) return -1;
    Site sites[LIMIT];
    int32_t count=0;
    for (int32_t r=0;r<rows;++r) {
        int begin=offsets[r],end=offsets[r+1];
        if (begin<0||end>atoms||end<=begin) return -2;
        int has_h=0;
        for (int i=begin;i<end;++i) {
            if (z[i]==1) has_h=1;
            else if (z[i]!=6) return -3;
        }
        if (!has_h) continue;
        const uint8_t *pbc=periodic+3*(size_t)r;
        int images=pbc[0]||pbc[1]||pbc[2];
        Vec lattice[3],dual[3];
        double ext[3];
        if (images) {
            for (int j=0;j<3;++j) for (int k=0;k<3;++k)
                lattice[j].v[k]=cells[9*(size_t)r+3*j+k];
            if (basis(lattice,dual,ext,CUTOFF)) return -4;
        }
        for (int h=begin;h<end;++h) if (z[h]==1) {
            if (count>=centers) return -5;
            double *out=design+3*CHANNELS*(size_t)count++;
            int n=0;
            for (int i=begin;i<end;++i) {
                Vec delta;
                for (int k=0;k<3;++k) delta.v[k]=pos[3*(size_t)i+k]-pos[3*(size_t)h+k];
                if (!images) {
                    if (h!=i && store_site(sites,&n,delta,z[i],out)) return -6;
                    continue;
                }
                int lo[3]={0},hi[3]={0},skip=0;
                for (int k=0;k<3;++k) if (pbc[k]) {
                    double c=-dot(delta,dual[k]);
                    if (!isfinite(c)||fabs(c)>1.e8) return -7;
                    lo[k]=(int)ceil(c-ext[k]);hi[k]=(int)floor(c+ext[k]);
                    if (lo[k]>hi[k]) { skip=1;break; }
                }
                if (skip) continue;
                for (int l=lo[0];l<=hi[0];++l)
                for (int m=lo[1];m<=hi[1];++m)
                for (int p=lo[2];p<=hi[2];++p) {
                    if (h==i&&!l&&!m&&!p) continue;
                    Vec d;
                    for (int k=0;k<3;++k)
                        d.v[k]=delta.v[k]+l*lattice[0].v[k]+m*lattice[1].v[k]+p*lattice[2].v[k];
                    if (store_site(sites,&n,d,z[i],out)) return -6;
                }
            }
            for (int i=0;i<n;++i) {
                const Site *u=sites+i;
                if (u->z!=6||u->d2>=1.9*1.9) continue;
                for (int j=0;j<n;++j) if (j!=i) {
                    const Site *v=sites+j;
                    if (j>i&&v->z==6&&v->d2<1.9*1.9)
                        three(u->d,v->d,1,0,out);
                    Vec y=diff(v->d,u->d);
                    double sq=dot(y,y);
                    if (sq<1.e-20) return -8;
                    if (sq<(v->z==6?2.05*2.05:1.9*1.9))
                        three(times(u->d,-1.),y,0,v->z==6,out);
                }
            }
        }
    }
    return count==centers ? 0 : -9;
}
