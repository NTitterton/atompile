// Both shafts accelerate. Reuse the idler experiment's two-body force routine.
#include "chain.c"

// Parameters: span, axial shift, contact width scale, two tooth periods,
// initial no-load reference angle on the output shaft, initial phase in
// teeth, dt, two moments of inertia, velocity decay, applied input torque,
// and two initial angular velocities. p uses eV, rad, A and ps.
int torque_pair(int na,const double *a,int nb,const double *b,
                const double *p,int n,double *out) {
    if(na<1 || nb<1 || na>1000000 || nb>1000000 || n<1 || n>2000000) return -1;
    for(int i=0;i<14;i++) if(!isfinite(p[i])) return -1;
    const double pa=p[3], pb=p[4], b0=p[5], dt=p[7];
    const double ia=p[8], ib=p[9], decay=p[10], drive=p[11];
    if(p[0]<=0 || p[2]<.95 || p[2]>1.05 || pa<=0 || pb<=0 || dt<=0 ||
       ia<=0 || ib<=0 || decay<0 || decay>1) return -1;
    Neighbors g={0};
    int count=-2;
    if(link_init(&g,na,a,nb,b,p[0],p[1],p[2])) goto cleanup;
    double x=0., y=b0+pb*p[6], u=p[12], v=p[13];
    double ta=0.,tb=0.,useful=0.;
    for(int i=0;i<=n;i++,out+=14) {
        if(i) {
            u+=.5*dt*(ta+drive)/ia;
            v+=.5*dt*tb/ib;
            x+=dt*u;
            y+=.5*dt*v;
            useful+=.5*ib*v*v*(1.-decay*decay);
            v*=decay;
            y+=.5*dt*v;
        }
        if(!isfinite(x) || !isfinite(y) || contact_link(&g,x,y,i==0,out+6)) goto cleanup;
        ta=out[10];
        tb=out[11];
        if(i) {
            u+=.5*dt*(ta+drive)/ia;
            v+=.5*dt*tb/ib;
        }
        out[0]=dt*i;
        out[1]=x;
        out[2]=y;
        out[3]=u;
        out[4]=v;
        out[5]=useful;
        out[13]=x/pa+(y-b0)/pb;
        if(fabs(out[13])>.45 || out[12]<.62 || i==n) {
            count=i+1;
            break;
        }
    }
cleanup:
    link_free(&g);
    return count;
}
