// A paused governed_pair integrator. The caller supplies one torque gain per
// interval. Keep the contact list and all accumulated work across decisions.
#include "chain.c"
#include <string.h>

typedef struct {
    Neighbors g;
    double p[23];
    double last;
    double row[18];
    int step;
    int ended;
} CommandState;

void command_free(CommandState *s) {
    if (s) {
        link_free(&s->g);
        free(s);
    }
}

static int blocked(const double *row, double stroke) {
    return fabs(row[13])>.45 || row[12]<.62 || fabs(row[14])>stroke;
}

CommandState *command_open(int na, const double *a, int nb, const double *b,
                           const double *p, double *out) {
    if (na<1 || nb<1 || na>1000000 || nb>1000000) return NULL;
    for (int i=0;i<23;i++) if (!isfinite(p[i])) return NULL;
    if (p[0]<=2*p[17] || p[17]<=0 || p[2]<.95 || p[2]>1.05 || p[3]<=0 || p[4]<=0 ||
        p[7]<=0 || p[8]<=0 || p[9]<=0 || p[14]<=0 || p[15]<=0 || p[10]<=0 || p[10]>1 ||
        p[16]<=0 || p[16]>1 || p[18]==0 || p[19]==0 || p[20]<=0 || p[20]>1.5) return NULL;
    CommandState *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    memcpy(s->p,p,sizeof(s->p));
    Neighbors *g=&s->g;
    if (link_init(g,na,a,nb,b,p[0]-2*p[17],p[1],p[2])) goto bad;
    g->span=p[0];
    double *r=s->row;
    r[2]=p[5]+p[4]*p[6];
    if (contact_link(g,0.,r[2],1,r+6)) goto bad;
    r[3]=p[12];
    r[4]=p[13];
    r[13]=(r[2]-p[5])/p[4];
    if (blocked(r,p[17])) goto bad;
    memcpy(out,r,sizeof(s->row));
    return s;
bad:
    command_free(s);
    return NULL;
}

int command_step(CommandState *s, int n, double gain, double *out) {
    if (!s || s->ended || n<1 || n>6000000-s->step ||
        !isfinite(gain) || gain<0 || gain>1.5) return -1;
    Neighbors *g=&s->g;
    const double *p=s->p, *r=s->row;
    const double d=p[0], pa=p[3], pb=p[4], b0=p[5], dt=p[7];
    const double ia=p[8], ib=p[9], drag=p[10], torque=p[11]*(gain/p[20]);
    const double mass=p[14], k=p[15], damp=p[16], stroke=p[17];
    double alpha=r[1], beta=r[2], wa=r[3], wb=r[4], x=r[14], v=r[15];
    double ta=r[10], tb=r[11], fx=r[7], work=r[5], heat=r[16], last=s->last;
    for (int i=1;i<=n;i++,out+=18) {
        // Use the same kick, drift, dissipation, drift, kick order as governor.c.
        wa += .5*dt*(ta+torque)/ia;
        wb += .5*dt*tb/ib;
        v += .5*dt*(fx-k*x)/mass;
        alpha += dt*wa;
        beta += .5*dt*wb;
        x += .5*dt*v;
        work += .5*ib*wb*wb*(1.-drag*drag);
        heat += .5*mass*v*v*(1.-damp*damp);
        wb *= drag;
        v *= damp;
        beta += .5*dt*wb;
        x += .5*dt*v;
        if (!isfinite(alpha) || !isfinite(beta) || !isfinite(x) || fabs(x)>2*stroke) goto bad;
        g->span=d+x;
        const double motion=g->a.radius*fabs(alpha-g->last_a)
                           +g->b.radius*fabs(beta-g->last_b)+fabs(x-last);
        const int fresh=motion>=skin;
        if (contact_link(g,alpha,beta,fresh,out+6)) goto bad;
        if (fresh) last=x;
        fx=out[7];
        ta=out[10];
        tb=out[11];
        wa += .5*dt*(ta+torque)/ia;
        wb += .5*dt*tb/ib;
        v += .5*dt*(fx-k*x)/mass;
        out[0]=(++s->step)*dt;
        out[1]=alpha; out[2]=beta; out[3]=wa; out[4]=wb; out[5]=work;
        out[13]=alpha/pa+(beta-b0)/pb;
        out[14]=x; out[15]=v; out[16]=heat;
        s->ended=blocked(out,stroke);
        out[17]=(i==n || s->ended)?0.:gain;
        if (s->ended || i==n) {
            s->last=last;
            memcpy(s->row,out,sizeof(s->row));
            return i;
        }
    }
bad:
    s->ended=1;
    return -2;
}
