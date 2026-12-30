// Rigid S8-H16 search only. Positions use input pitches and signed tracking error.
// No result replaces the original atom-by-atom launch check.
#include <math.h>
#include <stdint.h>
#include <stddef.h>

enum { NQ=4096, NE=701, S=64, D=8, METRICS=16 };
static const double PA=0.78539816339744830962, PB=0.39269908169872415481;
static const double SPAN=81.5, PITCH=42., LIMIT=.350;
typedef struct { double v, d; } Poly;
typedef struct { int m,n; double dq,de; const double *p; } Grid;
typedef struct { double energy,ta,tb,force2,gap; } Contact;

static int valid_grid(int m,int n){
    return m>=256 && m<=NQ && NQ%m==0 && S%(NQ/m)==0 &&
           n>=71 && n<=NE && n%2==1 && (NE-1)%(n-1)==0;
}

// Add the active atoms of this slab to the shared body. Two minimum distances
// are carried until conversion. Addresses are local q index, tooth and lag.
int im_add(int m,int n,const int32_t *word,int rows,const int32_t *idx,
           const double *fields,double *target) {
    if(!valid_grid(m,n) || rows<0 || rows>S*NE*5) return -1;
    for(int k=0;k<16;k++) if(word[k]<0 || word[k]>3) return -1;
    const int step=NQ/m,lag=(NE-1)/(n-1);
    for(int r=0;r<rows;r++,idx+=3){
        int i=idx[0],site=idx[1],j=idx[2];
        if(i<0||i>=S||j<0||j>=NE||site<0||site>=16) return -1;
        if(i%step || j%lag) continue;
        double *x=target+D*((i/step)*n+j/lag);
        const double *u=fields+D*(r*4+word[site]);
        for(int k=0;k<6;k++) x[k]+=u[k];
        for(int k=6;k<D;k++) x[k]=fmin(x[k],u[k]);
    }
    return 0;
}

// Convert contact vectors to energy and its first derivatives per grid step.
// The mixed derivative averages two differences. q is periodic, e is bounded.
int im_coeff(int m,int n,double *grid){
    if(!valid_grid(m,n)) return -1;
    double hq=16./m,he=.7/(n-1);
    for(int k=0;k<m*n;k++){
        double *p=grid+k*D;
        for(int i=0;i<D;i++) if(!isfinite(p[i])) return -1;
        if(p[6]<0. || p[7]<0.) return -1;
        double ta=p[4],tb=p[5];
        p[4]=p[1];
        p[5]=p[2];
        p[6]=p[3];
        p[1]=hq*(PB*tb-PA*ta);
        p[2]=-he*PB*tb;
    }
    for(int i=0;i<m;i++){
        const int a=((i+1)%m)*n,b=((i+m-1)%m)*n;
        for(int j=0;j<n;j++){
            double *p=grid+D*(i*n+j);
            double dx=.5*(grid[D*(a+j)+2]-grid[D*(b+j)+2]);
            double dy=j==0 ? p[D+1]-p[1] :
                (j==n-1 ? p[1]-p[1-D] : .5*(p[1+D]-p[1-D]));
            p[3]=.5*(dx+dy);
            if(!isfinite(p[1]+p[2]+p[3])) return -1;
        }
    }
    return 0;
}

static inline Poly cubic(double a,double b,double s,double t,double x){
    double d=b-a,v=3.*d-2.*s-t,w=s+t-2.*d;
    return (Poly){a+x*(s+x*(v+x*w)),s+x*(2.*v+3.*x*w)};
}
static inline double line(double a,double b,double x){ return a+x*(b-a); }
static inline double plane(const double *a,const double *b,int k,double x,double y){
    return line(line(a[k],a[k+D],y),line(b[k],b[k+D],y),x);
}
static inline Grid table(int m,int n,const double *data){
    return (Grid){m,n,m/16.,(n-1)/.7,data};
}

// The caller checks the two coordinates before interpolation.
static inline Contact field(const Grid *g,double q,double e){
    double u=q*g->dq,v=(e+LIMIT)*g->de;
    int i=(int)floor(u),j=(int)floor(v);
    if(j>=g->n-1) j=g->n-2;
    if(j<0) j=0;
    double x=u-i,y=v-j;
    i=(i%g->m+g->m)%g->m;
    const double *a=g->p+D*(i*g->n+j);
    const double *b=g->p+D*(((i+1)%g->m)*g->n+j);
    Poly left=cubic(a[0],a[D],a[2],a[2+D],y);
    Poly right=cubic(b[0],b[D],b[2],b[2+D],y);
    Poly da=cubic(a[1],a[1+D],a[3],a[3+D],y);
    Poly db=cubic(b[1],b[1+D],b[3],b[3+D],y);
    Poly r=cubic(left.v,right.v,da.v,db.v,x);
    Poly s=cubic(left.d,right.d,da.d,db.d,x);
    double dq=r.d*g->dq,de=s.v*g->de;
    double ta=-(dq+de)/PA,tb=-de/PB;
    double fx=plane(a,b,4,x,y),fz=plane(a,b,6,x,y),fy=-(ta+tb)/SPAN;
    return (Contact){r.v,ta,tb,fx*fx+fy*fy+fz*fz,plane(a,b,7,x,y)};
}

int im_points(int m,int n,const double *data,int count,const double *points,double *out){
    if(!valid_grid(m,n) || count<1 || count>1000000) return -1;
    Grid g=table(m,n,data);
    for(int i=0;i<count;i++,points+=2,out+=5){
        if(!(fabs(points[0])<=10000. && fabs(points[1])<=LIMIT)) return -1;
        Contact w=field(&g,points[0],points[1]);
        out[0]=w.energy;out[1]=w.ta;out[2]=w.tb;out[3]=sqrt(w.force2);out[4]=w.gap;
    }
    return 0;
}

static int seat(const Grid *g,int start,double load,double *answer){
    const int mid=g->n/2;
    const double *row=g->p+D*(start*(g->m/16)*g->n);
    int best=-1;
    double lowest=INFINITY;
    for(int sign=-1;sign<=1;sign+=2){
        for(int j=mid;j>=0 && j<g->n;j+=sign){
            const double *p=row+j*D;
            if(p[7]<=.6 || p[0]>=20.) break;
            double cost=p[0]-PB*load*(j-mid)/g->de;
            if(cost<lowest || (cost==lowest && j<best)) {lowest=cost;best=j;}
        }
    }
    if(best<=0 || best>=g->n-1) return 0;
    double lo=(best-1-mid)/g->de,hi=(best+1-mid)/g->de;
    if(field(g,start,lo).tb+load<0. || field(g,start,hi).tb+load>0.) return 0;
    for(int i=0;i<14;i++){
        double center=.5*(lo+hi);
        if(field(g,start,center).tb+load>0.) lo=center; else hi=center;
    }
    *answer=.5*(lo+hi);
    return 1;
}

// start code: 8*j + 4*free_driver + 2*from_rest + reverse.
// Coarse tests may leave the interpolated domain sooner than a direct trajectory.
static int launch(const Grid *g,int code,double dt_max,const double *args,double *out){
    const int j=code/8,free_driver=(code>>2)&1,cold=(code>>1)&1;
    const double sign=code&1 ? -1. : 1.;
    const double ia=args[0],ib=args[1],load=sign*args[2],drive=.5*load;
    const double desired=sign*PA/PITCH,ideal=-.5*desired;
    const double ramp=cold && !free_driver ? PITCH : 0.;
    const double duration=PITCH*16.+.5*ramp;
    const int steps=free_driver ? 2*(int)ceil(.5*duration/dt_max) : (int)ceil(duration/dt_max);
    const double dt=duration/steps,decay=exp(-dt*fabs(load/ideal)/ib);
    const double pi=4.*PA;
    double initial;
    for(int k=0;k<METRICS;k++) out[k]=0.;
    if(!seat(g,j,cold ? 0. : load,&initial)) return 0;
    out[1]=initial;
    double x=0.,y=initial*PB,u=cold ? 0. : desired,v=cold ? 0. : ideal;
    double y0=y,ym=y;
    Contact prev=field(g,j,initial);
    double start_energy=prev.energy+.5*ib*v*v+(free_driver ? .5*ia*u*u : 0.);
    double peak=fabs(initial),gap=prev.gap,force=prev.force2;
    double net=0.,positive=0.,useful=0.;
    for(int i=1;i<=steps;i++){
        double last=x;
        if(free_driver){
            u+=.5*dt*(prev.ta+drive)/ia;
            x+=dt*u;
        }else{
            double time=i*dt;
            x=time<ramp ? desired*.5*(time-ramp/pi*sin(pi*time/ramp)) : desired*(time-.5*ramp);
        }
        v+=.5*dt*prev.tb/ib;
        y+=.5*dt*v;
        useful+=.5*ib*v*v*(1.-decay*decay);
        v*=decay;
        y+=.5*dt*v;
        if(i==steps/2) ym=y;
        double q=x/PA,e=q+y/PB;
        if(!isfinite(q) || !isfinite(e)) return -1;
        if(fabs(q)>10000. || fabs(e)>LIMIT){out[0]=2.;return 0;}
        Contact now=field(g,j+q,e);
        if(now.gap<.62){out[0]=3.;return 0;}
        if(free_driver) u+=.5*dt*(now.ta+drive)/ia;
        v+=.5*dt*now.tb/ib;
        double dx=x-last;
        if(free_driver) {
            net+=drive*dx;
            positive+=fmax(0.,drive*dx);
        }else{
            net-=.5*dx*(now.ta+prev.ta);
            positive+=.5*(fmax(0.,-dx*now.ta)+fmax(0.,-dx*prev.ta));
        }
        peak=fmax(peak,fabs(e));
        gap=fmin(gap,now.gap);
        force=fmax(force,now.force2);
        prev=now;
    }
    double delta=prev.energy+.5*ib*v*v+(free_driver ? .5*ia*u*u : 0.)-start_energy;
    double delivered=sign*(y0-y);
    double scale=fmax(1e-8,fmax(positive,fmax(useful,fabs(delta))));
    double error=fabs(net-useful-delta)/scale;
    double supply=positive+fmax(0.,-delta);
    double effective=2.*ib*(1.-decay)/(dt*(1.+decay));
    out[0]=1.;out[2]=fabs(x)>1e-9 ? (y0-y)/(.5*x) : 0.;
    out[3]=(y-y0)/(duration*ideal);out[4]=(y-ym)/((steps-steps/2)*dt*ideal);
    out[5]=peak;out[6]=gap;out[7]=sqrt(force)*args[3];
    out[8]=supply;out[9]=error;out[10]=supply>1e-10 ? useful/supply : -1.;
    out[11]=effective*delivered/duration*args[4];
    out[12]=useful;out[13]=net;out[14]=positive;out[15]=delta;
    for(int k=0;k<METRICS;k++) if(!isfinite(out[k])) return -1;
    return 0;
}

int im_drive(int m,int n,const double *data,int count,const int32_t *codes,double dt,
             const double *params,double *out){
    if(!valid_grid(m,n) || count<1 || count>128 || !(dt>=.001 && dt<=.05)) return -1;
    for(int i=0;i<5;i++) if(!(params[i]>1.e-8 && params[i]<1.e9)) return -1;
    Grid g=table(m,n,data);
    for(int i=0;i<count;i++,out+=METRICS) {
        if(codes[i]<0 || codes[i]>=128 || launch(&g,codes[i],dt,params,out)) return -1;
    }
    return 0;
}
