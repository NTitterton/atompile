// Share the exact cutoffs, coordinate packing and neighbor-list rebuild of
// the two-rotor simulator. The idler has one angle and one polar inertia.
#include "../gears/trajectory.c"

static int link_init(Neighbors *g, int na, const double *a, int nb, const double *b,
                     double d, double h, double scale) {
    if (rotor(&g->a,na,a) || rotor(&g->b,nb,b)) return 1;
    g->order=malloc(sizeof(int)*(size_t)nb);
    if (!g->order) return 1;
    g->span=d;
    g->shift=h;
    for (int k=0;k<3;k++) {
        const double s=(3.4-.375*k)*scale;
        g->sigma[k]=s;
        g->r2[k]=s*s;
        g->reach2[k]=(3.*s+skin)*(3.*s+skin);
    }
    const double reach=3.*g->sigma[0]+skin;
    reduce(&g->a,d-g->b.radius-reach);
    reduce(&g->b,d-g->a.radius-reach);
    return 0;
}

static void link_free(Neighbors *g) {
    release(&g->a);
    release(&g->b);
    free(g->order);
    free(g->list);
}

// The seven outputs per mesh are energy, force xyz on its second rotor,
// torque on its first and second rotors, then the closest reduced distance.
static int contact_link(Neighbors *g, double theta, double phi, int first, double *out) {
    turn(&g->a,theta);
    turn(&g->b,phi);
    double bound=g->a.radius*fabs(theta-g->last_a)+g->b.radius*fabs(phi-g->last_b);
    if ((first || bound>=skin) && rebuild(g,theta,phi)) return 1;
    double E=0.,fx=0.,fy=0.,fz=0.,ta=0.,tb=0.,min2=1e6;
    for (int j=0;j<g->size;j++) {
        const Pair pair=g->list[j];
        const Site p=g->a.atoms[pair.i], q=g->b.atoms[pair.j];
        const double x=q.x+g->span-p.x,y=q.y-p.y,z=q.z+g->shift-p.z;
        const int k=pair.k;
        double r2=x*x+y*y+z*z;
        const double s2=g->r2[k];
        if (r2>=9.*s2) continue;
        if (r2/s2<min2) min2=r2/s2;
        if (r2<.25) r2=.25;
        const double t=s2/r2,t3=t*t*t;
        double e=e4[k]*t3*(t3-1.), f=6.*e4[k]*t3*(2.*t3-1.)/r2;
        if (r2>2.16*2.16*s2) {
            const double r=sqrt(r2), a=(r-2.16*g->sigma[k])/(.84*g->sigma[k]);
            const double sw=1.-a*a*(3.-2.*a);
            f=f*sw+e*6.*a*(1.-a)/(.84*g->sigma[k]*r);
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

// controls: spans/shifts, width, periods, nominal starting angles, two phase
// displacements, ramp, signed input speed, dt, two inertias and output decay.
// Each row has seven state variables followed by two contact records.
int chain(int na, const double *a, int nb, const double *b, int nc, const double *c,
          const double *p, int n, double *trace) {
    if (na<1 || nb<1 || nc<1 || na>1000000 || nb>1000000 || nc>1000000 ||
        n<1 || n>2000000) return -1;
    for(int j=0;j<19;j++) if (!isfinite(p[j])) return -1;
    const double pa=p[5],pb=p[6],pc=p[7],a0=p[8],b0=p[9],c0=p[10];
    const double ramp=p[13],rate=p[14],dt=p[15],ib=p[16],ic=p[17],decay=p[18];
    if (p[0]<=0 || p[2]<=0 || p[4]<.95 || p[4]>1.05 || pa<=0 || pb<=0 ||
        pc<=0 || ramp<0 || rate==0 || dt<=0 || ib<=0 || ic<=0 ||
        decay<0 || decay>1) return -1;
    int count=-2;
    Neighbors left={0},right={0};
    if (link_init(&left,na,a,nb,b,p[0],p[1],p[4]) ||
        link_init(&right,nb,b,nc,c,p[2],p[3],p[4])) goto done;
    if (p[0]+p[2]<=left.a.radius+right.b.radius+3.*left.sigma[0]) goto done;
    double beta=b0+pb*p[11],gamma=c0+pc*(p[12]-p[11]);
    double v=ramp ? 0. : -rate*pb/pa, w=ramp ? 0. : rate*pc/pa;
    double tb=0.,tc=0.,useful=0.;
    const double pi=acos(-1.);
    for (int m=0;m<=n;m++,trace+=21) {
        const double t=m*dt;
        const double alpha=a0+rate*(t<ramp ? .5*(t-ramp/pi*sin(pi*t/ramp)) : t-.5*ramp);
        if (m) {
            v+=.5*dt*tb/ib;
            w+=.5*dt*tc/ic;
            beta+=dt*v;
            gamma+=.5*dt*w;
            useful+=.5*ic*w*w*(1.-decay*decay);
            w*=decay;
            gamma+=.5*dt*w;
        }
        if (!isfinite(alpha) || !isfinite(beta) || !isfinite(gamma)) goto done;
        double *ab=trace+7,*bc=trace+14;
        if (contact_link(&left,alpha,beta,m==0,ab) ||
            contact_link(&right,beta,gamma,m==0,bc)) goto done;
        tb=ab[5]+bc[4];
        tc=bc[5];
        if (m) {
            v+=.5*dt*tb/ib;
            w+=.5*dt*tc/ic;
        }
        trace[0]=t; trace[1]=alpha; trace[2]=beta; trace[3]=gamma;
        trace[4]=v; trace[5]=w; trace[6]=useful;
        const double u=(alpha-a0)/pa+(beta-b0)/pb, z=(beta-b0)/pb+(gamma-c0)/pc;
        if (m==n || fabs(u)>.45 || fabs(z)>.45 || ab[6]<.62 || bc[6]<.62) {
            count=m+1;
            break;
        }
    }
done:
    link_free(&left);
    link_free(&right);
    return count;
}
