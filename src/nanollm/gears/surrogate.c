// Search approximation only. Re-evaluate the finalists with trajectory.c.
// Nodes store energy, two slopes, cross derivative, force and clearance.
#include <math.h>
#include <stddef.h>

enum { Q=32, P=128, N=16*Q, HEIGHT=P+1, POINT=8, SIZE=N*HEIGHT*POINT };
typedef struct { double value, slope; } Point;
typedef struct { double E, ua, ub, fx, fy, fz, gap; } Field;
typedef struct {
    const double *lo, *hi;
    double pa,pb,start,offset,trim,span;
} Rig;

static Point cubic(double a,double b,double s,double t,double x) {
    double d=b-a,l=3.*d-2.*s-t,h=s+t-2.*d;
    return (Point){a+x*(s+x*(l+x*h)),s+x*(2.*l+3.*x*h)};
}

static double linear(double a,double b,double x) {
    return a+(b-a)*x;
}

static Field surface(const double *grid,double q,double e,const Rig *r) {
    double u=q*Q,v=(e+.5)*P;
    int i=(int)floor(u),j=(int)floor(v);
    double x=u-i,y=v-j;
    i=(i%N+N)%N;
    const double *a=grid+POINT*(i*HEIGHT+j),*b=a+POINT;
    const double *c=grid+POINT*(((i+1)%N)*HEIGHT+j),*d=c+POINT;
    Point left=cubic(a[0],b[0],a[2],b[2],y);
    Point right=cubic(c[0],d[0],c[2],d[2],y);
    Point dx0=cubic(a[1],b[1],a[3],b[3],y);
    Point dx1=cubic(c[1],d[1],c[3],d[3],y);
    Point energy=cubic(left.value,right.value,dx0.value,dx1.value,x);
    Point de=cubic(left.slope,right.slope,dx0.slope,dx1.slope,x);
    double aux[4];
    for(int k=4;k<8;k++) {
        aux[k-4]=linear(linear(a[k],b[k],y),linear(c[k],d[k],y),x);
    }
    // Geometric constraint around the input shaft: Ta + Tb + span * Fy = 0.
    // Bilinear force interpolation otherwise overweights a very compressed
    // corner. Regress its other two components on Fy in the same cell.
    double gq=energy.slope*Q,ge=de.value*P;
    double fy=((gq+ge)/r->pa+ge/r->pb)/r->span;
    double w[4]={(1.-x)*(1.-y),(1.-x)*y,x*(1.-y),x*y};
    const double *nodes[4]={a,b,c,d};
    double variance=0.,cx=0.,cz=0.;
    for(int k=0;k<4;k++){
        double delta=nodes[k][5]-aux[1];
        variance+=w[k]*delta*delta;
        cx+=w[k]*delta*(nodes[k][4]-aux[0]);
        cz+=w[k]*delta*(nodes[k][6]-aux[2]);
    }
    // Cap the standardized shift at one local standard deviation.
    double den=variance+1.e-12;
    double weight=(fy-aux[1])/den;
    if(weight*weight*den>1.)weight=copysign(1./sqrt(den),weight);
    return (Field){energy.value,gq,ge,aux[0]+cx*weight,fy,aux[2]+cz*weight,aux[3]};
}

static Field both(Rig *r,double q,double e) {
    Field a=surface(r->lo,q+r->start,e,r);
    Field b=surface(r->hi,q+r->start+r->offset,e+r->trim,r);
    double u=a.ua+b.ua,v=a.ub+b.ub;
    // From dU = -Ta pa dq - Tb pb (de-dq).
    return (Field){a.E+b.E,-(u+v)/r->pa,-v/r->pb,a.fx+b.fx,a.fy+b.fy,
        a.fz+b.fz,fmin(a.gap,b.gap)};
}

static int make(const double *data,int count,int low,int high,const double *input,Rig *r) {
    if(low<0||high<0||low>=count||high>=count||count>512)return 1;
    for(int j=0;j<6;j++) if(!isfinite(input[j]))return 1;
    if(input[0]<.35||input[0]>.8||input[1]<.35||input[1]>.8||
       fabs(input[2])>128||fabs(input[3])>1.1||fabs(input[4])>.0625||input[5]<72.||input[5]>90.)return 1;
    *r=(Rig){data+SIZE*(size_t)low,data+SIZE*(size_t)high,input[0],input[1],
        input[2],input[3],input[4],input[5]};
    return 0;
}

int inspect_pair(const double *data,int count,int low,int high,const double *setup,
                 int n,const double *qe,double *out) {
    Rig r;
    if(make(data,count,low,high,setup,&r)||n<1||n>1000000)return 1;
    for(int i=0;i<n;i++,qe+=2,out+=7) {
        if(!(fabs(qe[0])<=100. && fabs(qe[1])<=.43))return 1;
        Field f=both(&r,qe[0],qe[1]);
        out[0]=f.E;out[1]=f.fx;out[2]=f.fy;out[3]=f.fz;
        out[4]=f.ua;out[5]=f.ub;out[6]=f.gap;
    }
    return 0;
}

static int initial(Rig *r,double load,double *e) {
    // Remain within the admissible interval containing the aligned pose.
    double cost=INFINITY;
    int winner=0;
    for(int sign=-1;sign<=1;sign+=2) {
        for(int k=0;k<=175;k++) {
            double y=k*.002*sign;
            Field f=both(r,0.,y);
            if(f.gap<=.60||f.E>=20.)break;
            double value=f.E-load*y*r->pb;
            if(value<cost){cost=value;winner=k*sign;}
        }
    }
    if(!isfinite(cost)||winner<=-175||winner>=175)return 0;
    double a=.002*(winner-1),b=.002*(winner+1);
    if(both(r,0.,a).ub+load<0 || both(r,0.,b).ub+load>0)return 0;
    for(int i=0;i<15;i++) {
        double mid=.5*(a+b);
        if(both(r,0.,mid).ub+load>0)a=mid;else b=mid;
    }
    *e=.5*(a+b);
    return 1;
}

int screen_pair(const double *data,int count,int low,int high,const double *setup,
                int pitches,int substeps,double pitch,double load,double inertia,
                double conversion,double *out) {
    Rig r;
    if(make(data,count,low,high,setup,&r)||pitches<1||pitches>48||
       substeps<64||substeps>4096||!(pitch>=10&&pitch<=200)||
       !(fabs(load)>.01&&fabs(load)<50)||!(isfinite(inertia)&&inertia>0.)||
       !(conversion>=1.0&&conversion<=2.0))return -1;
    double error=0.;
    if(!initial(&r,load,&error))return 0;
    double dt=pitch/substeps,dq=copysign(1./substeps,load);
    double speed=-copysign(r.pb/pitch,load),v=speed,begin=error;
    double decay=exp(-dt*fabs(load/speed)/inertia);
    Field last=both(&r,0.,error);
    double energy=last.E+.5*inertia*v*v;
    double peak=fabs(error),gap=last.gap,force2=0.;
    double positive=0.,net=0.,output=0.;
    int end=pitches*substeps;
    for(int i=0;i<=end;i++) {
        if(i>0){
            double half=v+.5*dt*last.ub/inertia;
            output+=.5*inertia*half*half*(1.-decay*decay);
            error+=.5*dt*half*(1.+decay)/r.pb+dq;
            if(!isfinite(error))return -1;
            if(fabs(error)>.43)return 2;
            Field curr=both(&r,i*dq,error);
            v=half*decay+.5*dt*curr.ub/inertia;
            double a=-last.ua*r.pa*dq,b=-curr.ua*r.pa*dq;
            net+=.5*(a+b);
            positive+=.5*(fmax(0.,a)+fmax(0.,b));
            last=curr;
        }
        force2=fmax(force2,last.fx*last.fx+last.fy*last.fy+last.fz*last.fz);
        peak=fmax(peak,fabs(error));
        gap=fmin(gap,last.gap);
        out[0]=(double)i/end;out[1]=begin;out[2]=peak;out[3]=gap;
        out[4]=sqrt(force2)*conversion;
        if(gap<.62)return 3;
    }
    double delta=last.E+.5*inertia*v*v-energy,supply=positive+fmax(0.,-delta);
    out[5]=1.-(error-begin)/(end*dq);
    out[6]=positive;out[7]=net;out[8]=output;out[9]=delta;
    out[10]=fabs(net-output-delta)/fmax(1.e-8,fmax(positive,fmax(output,fabs(delta))));
    out[11]=output/fmax(supply,1.e-10);
    return 1;
}
