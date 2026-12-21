/* Fast screening on a supplied rigid contact grid. No atom list is used at runtime.
   q = alpha / a, e = q + (beta - beta_ref) / b, both in teeth.
   Input rows carry derivatives per grid interval. */
#include <math.h>
#include <stddef.h>
#include <string.h>

enum { ANGLES=12, HEIGHT=49, WIDTH=7, OUT=16, DATA=6 };
enum { UNSEATED, COLLISION, SLIPPED, COMPLETED };

typedef struct { double v, d; } Cubic;
typedef struct { double energy, motor, torque, radial, axial, gap; } Point;
typedef struct {
    int rows;
    double a, b;
    const double *data;
} Grid;

static Cubic cubic(double a, double b, double p, double r, double x) {
    double c=3.*(b-a)-2.*p-r;
    double d=2.*(a-b)+p+r;
    return (Cubic){a+x*(p+x*(c+x*d)),p+x*(2.*c+3.*x*d)};
}

static double linear(double a, double b, double x) {
    return a+x*(b-a);
}

static double plane(const double *s, const double *t, int k, double x, double y) {
    return linear(linear(s[k],t[k],x),linear(s[WIDTH+k],t[WIDTH+k],x),y);
}

static Point field(const Grid *g, double q, double e) {
    double u=q*ANGLES, v=fmax(0.,fmin(48.,24.+e/.015));
    int i=(int)floor(u), j=(int)fmin(47.,v);
    double x=u-i, y=v-j;
    i=(i%g->rows+g->rows)%g->rows;
    const double *s=g->data+WIDTH*(HEIGHT*i+j);
    const double *t=g->data+WIDTH*(HEIGHT*((i+1)%g->rows)+j);
    /* Interpolate E and dE/dy in x. The two passes share the same potential. */
    Cubic p=cubic(s[0],t[0],s[1],t[1],x);
    Cubic r=cubic(s[WIDTH],t[WIDTH],s[WIDTH+1],t[WIDTH+1],x);
    Cubic dp=cubic(s[2],t[2],s[3],t[3],x);
    Cubic dr=cubic(s[WIDTH+2],t[WIDTH+2],s[WIDTH+3],t[WIDTH+3],x);
    Cubic z=cubic(p.v,r.v,dp.v,dr.v,y);
    double dq=cubic(p.d,r.d,dp.d,dr.d,y).v*ANGLES;
    double de=z.d/.015;
    /* Motor torque balances the driver contact torque. */
    return (Point){z.v,(dq+de)/g->a,-de/g->b,
                   plane(s,t,4,x,y),plane(s,t,5,x,y),plane(s,t,6,x,y)};
}

static int valid(int rows, double a, double b) {
    return rows>=ANGLES && rows<=ANGLES*128 && rows%ANGLES==0 &&
           a>0. && b>0. && isfinite(a) && isfinite(b);
}

/* Return energy, required motor torque, contact torque on output, two
   non-transverse force components and minimum reduced gap. */
int fast_inspect(const double *grid, int rows, double a, double b,
                 const double *qe, int count, double *out) {
    if (!valid(rows,a,b) || count<=0) return -1;
    Grid g={rows,a,b,grid};
    for (int k=0;k<count;k++,qe+=2,out+=DATA) {
        if (!(fabs(qe[0])<=512. && fabs(qe[1])<=.36)) return -2;
        Point p=field(&g,qe[0],qe[1]);
        out[0]=p.energy; out[1]=p.motor; out[2]=p.torque;
        out[3]=p.radial; out[4]=p.axial; out[5]=p.gap;
    }
    return 0;
}

static int seat(const Grid *g, double load, double scale, double *start) {
    double best=INFINITY;
    int where=0;
    for(int side=-1;side<=1;side+=2) {
        for(int k=0;k<=350;k++) {
            double e=(side*k)*.001;
            Point p=field(g,0.,e);
            if (p.gap/scale<=.60 || p.energy>=20.) break;
            double cost=p.energy-load*g->b*e;
            if (cost<best || (cost==best && k*side<where)) {
                best=cost;
                where=side*k;
            }
        }
    }
    if (!isfinite(best) || where<=-350 || where>=350) return 0;
    double lo=(where-1)*.001, hi=(where+1)*.001;
    if (field(g,0.,lo).torque+load<0. || field(g,0.,hi).torque+load>0.) return 0;
    for(int i=0;i<14;i++) {
        double m=.5*(lo+hi);
        if (field(g,0.,m).torque+load>0.) lo=m;
        else hi=m;
    }
    *start=.5*(lo+hi);
    return 1;
}

/* Input in eV, ps, Angstrom and radians, except tooth phases and force conversion.
   The caller supplies a shared normalized ramp for the first cold pitch. */
int fast_drive(const double *grid, int rows, const double *settings, int ticks,
               int cold, const double *ramp, double *out) {
    Grid g={rows,settings[0],settings[1],grid};
    double span=settings[2], step=settings[3], inertia=settings[4], decay=settings[5];
    double load=settings[6], scale=settings[7], conversion=settings[8];
    if (!valid(rows,g.a,g.b) || !(span>0. && step>0. && inertia>0. &&
        decay>0. && decay<=1. && fabs(load)>0. && scale>0. && conversion>0.) ||
        ticks<16 || ticks>4096 || ticks%2 || (cold!=0 && cold!=1)) return -1;
    int n=(rows/ANGLES)*ticks+cold*(ticks/2);
    double start=0.;
    memset(out,0,OUT*sizeof(*out));
    if (!seat(&g,cold ? 0. : load,scale,&start)) return 0;
    double sign=copysign(1.,load), w0=cold ? 0. : -sign*g.b/(ticks*step);
    double w=w0, beta=g.b*start, torque=0., previous=0., motor=0.;
    double e0=0., delta=0., net=0., pos=0., useful=0., peak=0., gap=INFINITY, force=0.;
    int status=COMPLETED, done=0;
    for(int i=0;i<=n;i++) {
        double q=sign*(cold && i<ticks ? ramp[i] : (double)i/ticks-.5*cold);
        if (i) {
            w+=.5*step*torque/inertia;
            beta+=.5*step*w;
            useful+=.5*inertia*w*w*(1.-decay*decay);
            w*=decay;
            beta+=.5*step*w;
        }
        double e=q+beta/g.b;
        if (!isfinite(e)) return -2;
        if (fabs(e)>.36) {
            /* Do not extrapolate contact forces. Keep the previous complete
               step's energy and position. The ungraded step only records exit. */
            status=SLIPPED;
            break;
        }
        Point p=field(&g,q,e);
        torque=p.torque;
        if (i) {
            w+=.5*step*torque/inertia;
            double dq=(q-previous)*g.a;
            net+=.5*dq*(p.motor+motor);
            pos+=.5*fabs(dq)*(fmax(0.,sign*p.motor)+fmax(0.,sign*motor));
        } else {
            e0=p.energy;
        }
        motor=p.motor;
        previous=q;
        double transverse=(motor-torque)/span;
        double f2=p.radial*p.radial+transverse*transverse+p.axial*p.axial;
        if (!i || f2>force) {
            out[14]=q;
            out[15]=e;
        }
        force=fmax(force,f2);
        peak=fmax(peak,fabs(e));
        gap=fmin(gap,p.gap/scale);
        delta=p.energy-e0+.5*inertia*(w*w-w0*w0);
        out[5]=q!=0. ? -(beta/g.b-start)/q : 0.;
        out[11]=useful;
        done=i;
        if (gap<.62) {
            status=COLLISION;
            break;
        }
    }
    useful=out[11];
    double denominator=pos+fmax(0.,-delta);
    out[0]=status;
    out[1]=done;
    out[2]=(double)done/n;
    out[3]=start;
    out[4]=status==SLIPPED ? .36 : peak;
    out[6]=sqrt(force)*conversion;
    out[7]=gap;
    out[8]=fabs(net-useful-delta)/fmax(1.e-8,fmax(pos,fmax(useful,fabs(delta))));
    out[9]=status==COMPLETED && denominator>1.e-10 ? useful/denominator : 0.;
    out[10]=net;
    out[12]=pos;
    out[13]=delta;
    for (int k=0;k<OUT;k++) if (!isfinite(out[k])) return -3;
    return 0;
}
