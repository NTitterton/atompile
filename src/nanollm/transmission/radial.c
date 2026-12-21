// One prescribed driver. The follower can rotate and its shaft can move along x.
// Positions are in angstroms, angles in radians, time in ps, energy in eV.
#include "chain.c"

// Match the prescribed-speed solver in trajectory.c down to the operation
// order of the switching gradient. The torque experiments use chain.c on
// both sides of their comparison. Its algebraically equivalent expression
// can produce a different trajectory after a hard impact.
static int support_contact(Neighbors *g, double theta, double phi, int fresh, double *out) {
    turn(&g->a,theta);
    turn(&g->b,phi);
    if(fresh && rebuild(g,theta,phi)) return 1;
    double E=0.,fx=0.,fy=0.,fz=0.,ta=0.,tb=0.,min2=1e6;
    for(int j=0;j<g->size;j++) {
        const Pair pair=g->list[j];
        const Site p=g->a.atoms[pair.i], q=g->b.atoms[pair.j];
        const double x=q.x+g->span-p.x,y=q.y-p.y,z=q.z+g->shift-p.z;
        const int k=pair.k;
        double r2=x*x+y*y+z*z;
        const double s2=g->r2[k];
        if(r2>=9.*s2) continue;
        if(r2/s2<min2) min2=r2/s2;
        if(r2<.25) r2=.25;
        const double t=s2/r2,t3=t*t*t;
        double e=e4[k]*t3*(t3-1.), f=6.*e4[k]*t3*(2.*t3-1.)/r2;
        if(r2>2.16*2.16*s2) {
            const double r=sqrt(r2), a=(r-2.16*g->sigma[k])/(.84*g->sigma[k]);
            const double sw=1.-a*a*(3.-2.*a), grad=6.*a*(1.-a)/(.84*g->sigma[k]*r);
            f=f*sw+e*grad;
            e*=sw;
        }
        E+=e;
        fx+=x*f; fy+=y*f; fz+=z*f;
        ta+=(p.y*x-p.x*y)*f;
        tb+=(q.x*y-q.y*x)*f;
    }
    out[0]=E; out[1]=fx; out[2]=fy; out[3]=fz;
    out[4]=ta; out[5]=tb; out[6]=sqrt(min2);
    return 0;
}

// Parameters: d0, axial, contact width, angular periods A/B, B reference and
// phase, ramp time, signed driver rate, dt, B inertia and decay, radial mass,
// stiffness, radial decay, stroke. Zero stiffness denotes the locked control.
int radial_pair(int na, const double *a, int nb, const double *b,
                const double *p, int n, double *out) {
    if(na<1 || na>1000000 || nb<1 || nb>1000000 || n<1 || n>2000000) return -1;
    for(int i=0;i<16;i++) if(!isfinite(p[i])) return -1;
    const double d=p[0],pa=p[3],pb=p[4],b0=p[5],ramp=p[7],rate=p[8];
    const double dt=p[9],I=p[10],drag=p[11],mass=p[12],k=p[13],damp=p[14],stroke=p[15];
    if(d<=2*stroke || stroke<=0 || p[2]<.95 || p[2]>1.05 || pa<=0 || pb<=0 ||
       ramp<0 || rate==0 || dt<=0 || I<=0 || mass<=0 || k<0 ||
       drag<=0 || drag>1 || damp<=0 || damp>1) return -1;
    const double pi=acos(-1.);
    Neighbors g={0};
    int count=-2;
    // Keep all atoms that could ever enter the list, even with the shaft
    // displaced all the way towards the driver. Allow extra room for the first crossing.
    if(link_init(&g,na,a,nb,b,d-(k?2*stroke:0),p[1],p[2])) goto cleanup;
    double beta=b0+pb*p[6],v=ramp?0.:-rate*(pb/pa);
    double x=0.,u=0.,tb=0.,fx=0.,work=0.,heat=0.,last=0.;
    for(int i=0;i<=n;i++,out+=16) {
        const double t=i*dt;
        const double alpha=t<ramp ? rate*.5*(t-ramp/pi*sin(pi*t/ramp)) : rate*(t-.5*ramp);
        if(i) {
            v+=.5*dt*tb/I;
            beta+=.5*dt*v;
            work+=.5*I*v*v*(1.-drag*drag);
            v*=drag;
            beta+=.5*dt*v;
            if(k) {
                u+=.5*dt*(fx-k*x)/mass;
                x+=.5*dt*u;
                heat+=.5*mass*u*u*(1.-damp*damp);
                u*=damp;
                x+=.5*dt*u;
            }
        }
        if(!isfinite(beta) || !isfinite(x) || !isfinite(alpha)) goto cleanup;
        // Stop before evaluating forces outside the range used for elimination.
        if(fabs(x)>2*stroke) {
            count=-3;
            break;
        }
        g.span=d+x;
        const double bound=g.a.radius*fabs(alpha-g.last_a)
                          +g.b.radius*fabs(beta-g.last_b)+fabs(x-last);
        const int fresh=(i==0 || bound>=skin);
        if(support_contact(&g,alpha,beta,fresh,out+8)) goto cleanup;
        if(fresh) last=x;
        fx=out[9];
        tb=out[13];
        if(i) {
            v+=.5*dt*tb/I;
            if(k) u+=.5*dt*(fx-k*x)/mass;
        }
        out[0]=t;out[1]=alpha;out[2]=beta;out[3]=v;
        out[4]=x;out[5]=u;out[6]=work;out[7]=heat;
        out[15]=(beta-b0)/pb+alpha/pa;
        if(fabs(out[15])>.45 || out[14]<.62 || fabs(x)>stroke || i==n) {
            count=i+1;
            break;
        }
    }
cleanup:
    link_free(&g);
    return count;
}
