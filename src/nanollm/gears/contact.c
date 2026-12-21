// Conservative nonbonded rigid-rotor screen, units eV, angstrom, radians.
// Cross-component pairs only. CH.airebo LJ parameters without reactive terms.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {double x, y, z; int h;} Site;
enum { BINS=256 }; // Only the y direction is binned, pitch 5.5 A.
static const double e4[3]={4.*.002843732471143,4.*.002064935027177,4.*.001499422575693};

int contacts(int na, const double *a, int nb, const double *b, int n,
             const double *pose, double factor, double *out) {
    const double sigma[3]={3.4*factor,3.025*factor,2.65*factor};
    const double cutoff=3.*sigma[0];
    const double ss[3]={sigma[0]*sigma[0],sigma[1]*sigma[1],sigma[2]*sigma[2]};
    double ra=0.,rb=0.;
    for(int i=0;i<na;i++)ra=fmax(ra,a[4*i]*a[4*i]+a[4*i+1]*a[4*i+1]);
    for(int i=0;i<nb;i++)rb=fmax(rb,b[4*i]*b[4*i]+b[4*i+1]*b[4*i+1]);
    ra=sqrt(ra);rb=sqrt(rb);
    if(ra>600.||rb>600.||cutoff>11.)return 1;
    Site *sites=malloc(2*(size_t)nb*sizeof(Site));
    if(!sites)return 2;
    Site *temp=sites+nb;
    const double ca2=(ra+cutoff)*(ra+cutoff),cb2=(rb+cutoff)*(rb+cutoff);
    for(int job=0;job<n;job++,pose+=4,out+=8) {
        const double ca=cos(pose[0]),sa=sin(pose[0]),cb=cos(pose[1]),sb=sin(pose[1]);
        const double d=pose[2],dz=pose[3];
        int head[BINS+1]={0},cursor[BINS];
        int m=0;
        for(int j=0;j<nb;j++) {
            const double *q=b+4*j;
            double x=q[0]*cb-q[1]*sb;
            if(x+d>ra+cutoff) continue;
            double y=q[0]*sb+q[1]*cb;
            if((x+d)*(x+d)+y*y>ca2) continue;
            int g=(int)(y/5.5+128.);
            temp[m++]=(Site){x,y,q[2]+dz,(int)q[3]};
            head[g+1]++;
        }
        for(int j=0;j<BINS;j++){
            cursor[j]=head[j];
            head[j+1]+=head[j];
        }
        for(int j=0;j<m;j++){
            int g=(int)(temp[j].y/5.5+128.);
            sites[cursor[g]++]=temp[j];
        }
        double min2=1e6,ratio2=1e6;
        double E=0,fx=0,fy=0,fz=0,ta=0,tb=0;
        for(int i=0;i<na;i++){
            const double *p=a+4*i;
            double x=p[0]*ca-p[1]*sa;
            if(x<d-rb-cutoff)continue;
            double y=p[0]*sa+p[1]*ca;
            if((x-d)*(x-d)+y*y>cb2)continue;
            int start=(int)(y/5.5+128.);
            for(int j=head[start-2];j<head[start+3];j++){
                const Site q=sites[j];
                double u=q.x+d-x,v=q.y-y,w=q.z-p[2];
                int k=(int)p[3]+q.h;
                double s2=ss[k], r2=u*u+v*v+w*w;
                if(r2>=9.*s2)continue;
                min2=r2<min2?r2:min2;
                ratio2=r2/s2<ratio2?r2/s2:ratio2;
                // The minimum distance separately disqualifies collisions.
                r2=r2<.25?.25:r2;
                double sr=s2/r2,p6=sr*sr*sr;
                double e=e4[k]*p6*(p6-1.), scale=6.*e4[k]*p6*(2.*p6-1.)/r2;
                if(r2>2.16*2.16*s2) {
                    double r=sqrt(r2), t=(r-2.16*sigma[k])/(.84*sigma[k]);
                    double sw=1.-t*t*(3.-2.*t), grad=6.*t*(1.-t)/(.84*sigma[k]*r);
                    scale=scale*sw+e*grad;
                    e*=sw;
                }
                E+=e;
                fx+=u*scale; fy+=v*scale; fz+=w*scale;
                ta+=(y*u-x*v)*scale; tb+=(q.x*v-q.y*u)*scale;
            }
        }
        out[0]=E;out[1]=fx;out[2]=fy;out[3]=fz;out[4]=ta;out[5]=tb;
        out[6]=sqrt(min2);out[7]=sqrt(ratio2);
    }
    free(sites);
    return 0;
}
