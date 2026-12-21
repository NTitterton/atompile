/* Nonreactive inter-piece forces on two bodies rotating about fixed skew axes.
 * Coordinates in Angstrom, energy in eV. Same switched LJ parameters as contact.c.
 * Row format: projection on the rotation axis, cosine arm, sine arm, hydrogen. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH=10, DIM=8, BINS=128, MAX_PAIRS=2000000 };
static const double sig[3]={3.4,3.025,2.65};
static const double four[3]={4.*.002843732471143,4.*.002064935027177,4.*.001499422575693};
static const double skin=.85;
typedef struct {double x,y,z,dx,dy,dz;int h;} Site;
typedef struct {int i,j,k;} Pair;
typedef struct {
    const double *raw;
    double reach;
    int n;
    Site *at;
} Part;
typedef struct {
    Part a,b;
    int *next;
    double alpha,beta;
    Pair *pairs;
    int n,cap,valid;
} System;

static int part(Part *p,int n,const double *raw){
    if(n<=0 || n>100000)return 1;
    p->n=n; p->raw=raw;
    p->at=malloc(sizeof(Site)*(size_t)n);
    if(!p->at)return 1;
    for(int i=0;i<n;i++,raw+=WIDTH){
        for(int k=0;k<WIDTH;k++)if(!isfinite(raw[k])||fabs(raw[k])>100.)return 1;
        if(raw[9]!=0. && raw[9]!=1.)return 1;
        p->at[i].h=(int)raw[9];
        double a=0.,b=0.,d=0.;
        for(int k=3;k<6;k++){
            a+=raw[k]*raw[k]; b+=raw[k+3]*raw[k+3];d+=raw[k]*raw[k+3];
        }
        /* Upper bound of the operator norm, even for imperfect arm vectors. */
        double r=sqrt(fmax(a,b)+fabs(d));
        if(r>p->reach)p->reach=r;
    }
    return 0;
}

static void dispose(System *s){
    free(s->a.at); free(s->b.at);
    free(s->next); free(s->pairs);
}

static int init(System *s,int na,const double *a,int nb,const double *b){
    if(part(&s->a,na,a)||part(&s->b,nb,b))return 1;
    s->next=malloc(sizeof(int)*(size_t)nb);
    return s->next ? 0 : 1;
}

static void rotate(Part *p,double angle){
    double c=cos(angle),s=sin(angle);
    const double *r=p->raw;
    Site *f=p->at;
    for(int i=0;i<p->n;i++,r+=WIDTH,f++){
        f->x=r[0]+r[3]*c+r[6]*s; f->dx=r[6]*c-r[3]*s;
        f->y=r[1]+r[4]*c+r[7]*s; f->dy=r[7]*c-r[4]*s;
        f->z=r[2]+r[5]*c+r[8]*s; f->dz=r[8]*c-r[5]*s;
    }
}

static int bin(double x){
    return (int)(x/6.+64.);
}

static int rebuild(System *s,double a,double b){
    int head[BINS];
    for(int i=0;i<BINS;i++)head[i]=-1;
    double reach2[3];
    for(int k=0;k<3;k++){
        double r=3.*sig[k]+skin;
        reach2[k]=r*r;
    }
    double low=1e6,high=-1e6;
    for(int i=0;i<s->a.n;i++){
        const Site p=s->a.at[i];
        if(p.y<low)low=p.y;
        if(p.y>high)high=p.y;
    }
    const double r=3.*sig[0]+skin;
    double zl=1e6,zh=-1e6;
    for(int j=0;j<s->b.n;j++){
        const Site q=s->b.at[j];
        if(q.y<low-r||q.y>high+r)continue;
        if(q.z<zl)zl=q.z;
        if(q.z>zh)zh=q.z;
        int u=bin(q.x);
        if(u<0||u>=BINS)return 1;
        s->next[j]=head[u];
        head[u]=j;
    }
    s->n=0;
    for(int i=0;i<s->a.n;i++){
        const Site p=s->a.at[i];
        if(p.z<zl-r||p.z>zh+r)continue;
        int u=bin(p.x);
        if(u<2||u>=BINS-2)return 1;
        for(int v=u-2;v<=u+2;v++)for(int j=head[v];j>=0;j=s->next[j]){
            const Site q=s->b.at[j];
            double x=q.x-p.x,y=q.y-p.y,z=q.z-p.z;
            int k=q.h+p.h;
            if(x*x+y*y+z*z>=reach2[k])continue;
            if(s->n==s->cap){
                if(s->cap>=MAX_PAIRS)return 1;
                int cap=s->cap?2*s->cap:4096;
                if(cap>MAX_PAIRS)cap=MAX_PAIRS;
                Pair *bigger=realloc(s->pairs,sizeof(Pair)*(size_t)cap);
                if(!bigger)return 1;
                s->pairs=bigger;s->cap=cap;
            }
            s->pairs[s->n++]=(Pair){i,j,k};
        }
    }
    s->alpha=a;s->beta=b;s->valid=1;
    return 0;
}

/* Energy, force ON THE SECOND BODY, both torques, closest active distance and ratio. */
static int sample(System *s,double alpha,double beta,double *out){
    if(!isfinite(alpha)||!isfinite(beta)||fabs(alpha)>1e4||fabs(beta)>1e4)return 1;
    rotate(&s->a,alpha);rotate(&s->b,beta);
    if(!s->valid||fabs(alpha-s->alpha)*s->a.reach+fabs(beta-s->beta)*s->b.reach>=skin-1e-9)
        if(rebuild(s,alpha,beta))return 1;
    double energy=0.,fx=0.,fy=0.,fz=0.,ta=0.,tb=0.,minr=1e6,minq=1e6;
    for(int n=0;n<s->n;n++){
        const Pair ij=s->pairs[n];
        const Site *p=s->a.at+ij.i,*q=s->b.at+ij.j;
        double x=q->x-p->x,y=q->y-p->y,z=q->z-p->z;
        int k=ij.k;
        double s2=sig[k]*sig[k],r2=x*x+y*y+z*z;
        if(r2>=9.*s2)continue;
        if(r2<minr)minr=r2;
        if(r2/s2<minq)minq=r2/s2;
        /* No configuration with a pair this close is accepted. */
        if(r2<.25)r2=.25;
        double sr=s2/r2,p6=sr*sr*sr;
        double e=four[k]*p6*(p6-1.),scale=6.*four[k]*p6*(2.*p6-1.)/r2;
        if(r2>2.16*2.16*s2){
            double r=sqrt(r2),t=(r-2.16*sig[k])/(.84*sig[k]);
            double w=1.-t*t*(3.-2.*t),grad=6.*t*(1.-t)/(.84*sig[k]*r);
            scale=scale*w+e*grad;e*=w;
        }
        energy+=e;
        fx+=scale*x;fy+=scale*y;fz+=scale*z;
        ta-=scale*(x*p->dx+y*p->dy+z*p->dz);
        tb+=scale*(x*q->dx+y*q->dy+z*q->dz);
    }
    out[0]=energy;out[1]=fx;out[2]=fy;out[3]=fz;out[4]=ta;out[5]=tb;
    out[6]=sqrt(minr);out[7]=sqrt(minq);
    return 0;
}

int bevel_scan(int na,const double *a,int nb,const double *b,
               int n,const double *angles,double *result){
    if(n<=0||n>5000000)return 1;
    System s={0};
    int status=init(&s,na,a,nb,b);
    for(int i=0;i<n&&!status;i++,angles+=2,result+=DIM)
        status=sample(&s,angles[0],angles[1],result);
    dispose(&s);
    return status;
}

static const double twopi=6.28318530717958647693;
enum { TRACE=24 };

/* The single-angle support potential is periodic. The stored torque is -dE/dtheta.
 * Interpolate energy by a cubic with exact endpoint slopes. Obtain torque from
 * that same interpolant. Reaction components do not enter the equations of motion. */
static void bearing(int n,const double *table,double theta,double *out){
    double h=twopi/n,t=theta/h;
    int m=(int)floor(t);
    t-=m;
    int i=m%n;if(i<0)i+=n;
    const double *a=table+DIM*i,*b=table+DIM*((i+1)%n);
    double diff=b[0]-a[0];
    double u=-h*a[5], v=-h*b[5];
    double d=3.*diff-2.*u-v,e=v+u-2.*diff;
    out[0]=a[0]+t*(u+t*(d+t*e));
    for(int j=1;j<=3;j++)out[j]=a[j]+t*(b[j]-a[j]);
    out[4]=0.;
    out[5]=-(u+t*(2.*d+3.*e*t))/h;
    out[6]=t<=.5?a[6]:b[6];
    out[7]=t<=.5?a[7]:b[7];
}

int bevel_support(int n,const double *table,int count,const double *theta,double *out){
    if(n<8||n>1000000||count<1||count>5000000)return 1;
    for(int i=0;i<count;i++){
        if(!isfinite(theta[i])||fabs(theta[i])>1e4)return 1;
        bearing(n,table,theta[i],out+DIM*i);
    }
    return 0;
}

/* A prescribed drive and free follower with viscous load. Both positive angular
 * velocities give the same local translation at the mesh in this CAD frame.
 * 0..8: time, alpha, beta, follower speed, load work, total potential, drive
 * contact torque, output contact torque, mesh r/sigma. The remaining columns
 * are Cartesian forces, individual energy and torque terms, and mesh gap. */
int bevel_drive(int na,const double *a,int nb,const double *b,
                int nodes,const double *drive,const double *follower,
                int n,const double *args,double *trace){
    for(int i=0;i<9;i++)if(!isfinite(args[i]))return -1;
    double dt=args[0],omega=args[1],ramp=args[2],inertia=args[3],drag=args[4],
        beta=args[5],drive_shift=args[6],output_shift=args[7],offset=args[8];
    if(n<1||n>1000000||dt<=0.||dt>.05||fabs(omega)>.5||ramp<0.||
        inertia<=0.||drag<0.||nodes<8||nodes>1000000||
        fabs(drive_shift)>twopi||fabs(output_shift)>twopi||fabs(offset)>twopi)return -1;
    System s={0};
    int status=-2;
    if(init(&s,na,a,nb,b))goto end;
    double v=ramp>0.?0.:omega,decay=exp(-dt*drag/inertia),work=0.,tb=0.;
    for(int i=0;i<=n;i++,trace+=TRACE){
        double t=i*dt;
        double alpha=offset+omega*((t<ramp)?0.5*t*t/ramp:t-0.5*ramp);
        if(i){
            v+=.5*dt*tb/inertia;
            beta+=.5*dt*v;
            double prev=v;
            v*=decay;
            work+=.5*inertia*(prev-v)*(prev+v);
            beta+=.5*dt*v;
        }
        double f[DIM],a0[DIM],b0[DIM];
        if(sample(&s,alpha,beta,f))goto end;
        bearing(nodes,drive,alpha-drive_shift,a0);
        bearing(nodes,follower,beta-output_shift,b0);
        tb=f[5]+b0[5];
        if(i)v+=.5*dt*tb/inertia;
        trace[0]=t;trace[1]=alpha;trace[2]=beta;trace[3]=v;trace[4]=work;
        trace[5]=f[0]+a0[0]+b0[0]; trace[6]=f[4]+a0[5]; trace[7]=tb;trace[8]=f[7];
        for(int j=0;j<3;j++){
            trace[9+j]=f[j+1];trace[12+j]=a0[j+1];trace[15+j]=b0[j+1];
        }
        trace[18]=f[0];trace[19]=a0[0];trace[20]=b0[0];
        trace[21]=a0[5];trace[22]=b0[5];trace[23]=f[6];
        status=i+1;
        if(fabs(beta-alpha)>.45*(twopi/8.)||f[7]<.62)break;
        if(i<n)status=-2;
    }
end:
    dispose(&s);
    return status;
}
