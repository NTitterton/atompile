// Three free rotations and a translating output, driven by constant torque.
// The two links share one set of idler sites and one angular momentum.
#include "chain.c"

// Parameters: d1,z1,d2,z2,scale, periods[3], nominal angles[3], seated
// phases[2], timestep, inertias[3], brake decay, torque, rates[3], sliding
// mass, spring stiffness, translation decay, stroke. Internal units eV, A, ps.
int free_idler(int na, const double *a, int nb, const double *b, int nc, const double *c,
               const double *p, int n, double *out) {
    if (na<1 || nb<1 || nc<1 || na>1000000 || nb>1000000 || nc>1000000 ||
        n<1 || n>6000000) return -1;
    for (int i=0;i<26;i++) if (!isfinite(p[i])) return -1;
    const double d=p[0],e=p[2],pa=p[5],pb=p[6],pc=p[7],a0=p[8],b0=p[9],c0=p[10];
    const double dt=p[13],ia=p[14],ib=p[15],ic=p[16],drag=p[17],motor=p[18];
    const double mass=p[22],k=p[23],damp=p[24],stroke=p[25];
    if (stroke<=0 || d<=0 || e<=2*stroke || p[4]<.95 || p[4]>1.05 ||
        pa<=0 || pb<=0 || pc<=0 || fabs(p[11])>.35 || fabs(p[12])>.35 ||
        dt<=0 || ia<=0 || ib<=0 || ic<=0 || drag<=0 || drag>1 || mass<=0 ||
        k<=0 || damp<=0 || damp>1) return -1;
    int count=-2;
    Neighbors left={0},right={0};
    if (link_init(&left,na,a,nb,b,d,p[1],p[4]) ||
        link_init(&right,nb,b,nc,c,e-2*stroke,p[3],p[4])) goto done;
    if (d+e-2*stroke <= left.a.radius+right.b.radius+3.*left.sigma[0]) goto done;
    double alpha=a0,beta=b0+pb*p[11],gamma=c0+pc*(p[12]-p[11]);
    double wa=p[19],wb=p[20],wc=p[21],x=0.,v=0.,last=0.;
    double ta=0.,tb=0.,tc=0.,fx=0.,work=0.,heat=0.;
    for(int m=0;m<=n;m++,out+=25) {
        if (m) {
            wa+=.5*dt*(ta+motor)/ia;
            wb+=.5*dt*tb/ib;
            wc+=.5*dt*tc/ic;
            v+=.5*dt*(fx-k*x)/mass;
            alpha+=dt*wa;
            beta+=dt*wb;
            gamma+=.5*dt*wc;
            x+=.5*dt*v;
            work+=.5*ic*wc*wc*(1.-drag*drag);
            heat+=.5*mass*v*v*(1.-damp*damp);
            wc*=drag;
            v*=damp;
            gamma+=.5*dt*wc;
            x+=.5*dt*v;
        }
        if (!isfinite(alpha) || !isfinite(beta) || !isfinite(gamma) || !isfinite(x)) goto done;
        if (fabs(x)>2*stroke) {
            count=-3;
            break;
        }
        right.span=e+x;
        const double moved=right.a.radius*fabs(beta-right.last_a)
                           +right.b.radius*fabs(gamma-right.last_b)+fabs(x-last);
        const int fresh=(m==0 || moved>=skin);
        double *ab=out+11,*bc=out+18;
        if (contact_link(&left,alpha,beta,m==0,ab) ||
            contact_link(&right,beta,gamma,fresh,bc)) goto done;
        if (fresh) last=x;
        ta=ab[4];
        tb=ab[5]+bc[4];
        tc=bc[5];
        fx=bc[1];
        if (m) {
            wa+=.5*dt*(ta+motor)/ia;
            wb+=.5*dt*tb/ib;
            wc+=.5*dt*tc/ic;
            v+=.5*dt*(fx-k*x)/mass;
        }
        out[0]=m*dt;
        out[1]=alpha; out[2]=beta; out[3]=gamma;
        out[4]=wa; out[5]=wb; out[6]=wc;
        out[7]=x; out[8]=v; out[9]=work; out[10]=heat;
        double u=(alpha-a0)/pa+(beta-b0)/pb,z=(beta-b0)/pb+(gamma-c0)/pc;
        if (m==n || fabs(u)>.45 || fabs(z)>.45 || ab[6]<.62 || bc[6]<.62 || fabs(x)>stroke) {
            count=m+1;
            break;
        }
    }
done:
    link_free(&left);
    link_free(&right);
    return count;
}
