// Rigid rotor BAOAB. The slow, independently stepped reference is dynamics.py.
// Compile separately so existing energy grids retain their original source hash.
#include "contact.c"

enum { LIMIT=1048576 };
static const double skin = 0.85;
typedef struct { int i, j, k; } Pair;
typedef struct {
    Site *atoms;
    double *x0, *y0;
    int n;
    double radius;
} Rotor;

typedef struct {
    Rotor a, b;
    int *order;
    Pair *list;
    int size;
    int capacity;
    double last_a, last_b;
    double r2[3], sigma[3], reach2[3];
    double span, shift;
} Neighbors;

static int rotor(Rotor *r, int n, const double *xyz) {
    r->atoms = malloc(sizeof(Site) * (size_t)n);
    r->x0 = malloc(sizeof(double) * (size_t)n);
    r->y0 = malloc(sizeof(double) * (size_t)n);
    if (!r->atoms || !r->x0 || !r->y0) return 1;
    r->n=n;
    r->radius=0.;
    for(int i=0; i<n; i++) {
        const double *p=xyz+4*i;
        if(!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
           !(p[3]==0. || p[3]==1.)) return 1;
        r->x0[i]=p[0];
        r->y0[i]=p[1];
        r->atoms[i]=(Site){p[0],p[1],p[2],(int)p[3]};
        r->radius=fmax(r->radius,p[0]*p[0]+p[1]*p[1]);
    }
    r->radius=sqrt(r->radius);
    return r->radius>600.;
}

static void release(Rotor *r) {
    free(r->atoms);
    free(r->x0);
    free(r->y0);
}

static void turn(Rotor *r, double angle) {
    const double c=cos(angle),s=sin(angle);
    for(int i=0; i<r->n; i++) {
        r->atoms[i].x = c*r->x0[i]-s*r->y0[i];
        r->atoms[i].y = s*r->x0[i]+c*r->y0[i];
    }
}

static void reduce(Rotor *r, double lower) {
    if (lower<=0) return;
    int n=0;
    for(int i=0;i<r->n;i++) {
        if(r->x0[i]*r->x0[i]+r->y0[i]*r->y0[i]<lower*lower) continue;
        r->x0[n]=r->x0[i];
        r->y0[n]=r->y0[i];
        r->atoms[n++]=r->atoms[i];
    }
    r->n=n;
}

static int rebuild(Neighbors *ctx, double alpha, double beta) {
    const double reach=3.*ctx->sigma[0]+skin;
    const double d=ctx->span;
    const double bound_a=ctx->a.radius+reach, bound_b=ctx->b.radius+reach;
    int count=0;
    ctx->last_a=alpha;
    ctx->last_b=beta;
    ctx->size=0;
    for(int j=0;j<ctx->b.n;j++) {
        Site p=ctx->b.atoms[j];
        if(p.x+d>bound_a || (p.x+d)*(p.x+d)+p.y*p.y>bound_a*bound_a) continue;
        ctx->order[count++]=j;
    }
    for(int i=0;i<ctx->a.n;i++) {
        Site p=ctx->a.atoms[i];
        if(p.x<d-bound_b || (p.x-d)*(p.x-d)+p.y*p.y>bound_b*bound_b) continue;
        for(int m=0;m<count;m++) {
            int j=ctx->order[m];
            Site q=ctx->b.atoms[j];
            double u=q.x+d-p.x,v=q.y-p.y,w=q.z+ctx->shift-p.z;
            int k=p.h+q.h;
            if(u*u+v*v+w*w>=ctx->reach2[k]) continue;
            if(ctx->size>=ctx->capacity) {
                int cap=ctx->capacity==0 ? 4096 : ctx->capacity*2;
                if(cap>LIMIT) return 1;
                Pair *list=realloc(ctx->list,sizeof(Pair)*(size_t)cap);
                if(!list) return 1;
                ctx->capacity=cap; ctx->list=list;
            }
            ctx->list[ctx->size++]=(Pair){i,j,k};
        }
    }
    return 0;
}

// Inputs after xyz are scalar dynamics parameters and an upper bound n on steps.
// The result is n+1 rows of 11 numbers. A positive return gives the rows written.
int advance(int na, const double *a, int nb, const double *b, const double *args, int n, double *trace) {
    const double d=args[0], dz=args[1], factor=args[2];
    const double start=args[3], phase=args[4], pa=args[5], pb=args[6];
    const double ramp=args[7], rate=args[8], dt=args[9], inertia=args[10];
    const double decay=args[11], conversion=args[12];
    double v=args[13];
    if (na<1 || nb<1 || na>1000000 || nb>1000000 || n<1 || n>5000000 ||
        d<=0 || factor<.95 || factor>1.05 || dt<=0 || inertia<=0 || pa<=0 || pb<=0) return -1;
    for(int i=0;i<14;i++) if(!isfinite(args[i])) return -1;
    int status=-2;
    Neighbors ctx={0};
    if(rotor(&ctx.a,na,a) || rotor(&ctx.b,nb,b)) goto cleanup;
    ctx.order=malloc(sizeof(int)*(size_t)nb);
    if(!ctx.order) goto cleanup;
    ctx.span=d;
    ctx.shift=dz;
    for(int k=0;k<3;k++) {
        double s=(k==0 ? 3.4 : k==1 ? 3.025 : 2.65)*factor;
        ctx.sigma[k]=s;
        ctx.r2[k]=s*s;
        ctx.reach2[k]=(3.*s+skin)*(3.*s+skin);
    }
    const double cutoff=3.*ctx.sigma[0]+skin;
    reduce(&ctx.a,d-ctx.b.radius-cutoff);
    reduce(&ctx.b,d-ctx.a.radius-cutoff);
    double beta=start+pb*phase, tb=0., useful=0.;
    const double pi=acos(-1.);
    for(int m=0;m<=n;m++,trace+=11) {
        double t=m*dt;
        double alpha=t<ramp ? rate*.5*(t-ramp/pi*sin(pi*t/ramp)) : rate*(t-.5*ramp);
        if (m) {
            v+=.5*dt*tb/inertia;
            beta+=.5*dt*v;
            useful+=.5*inertia*v*v*(1.-decay*decay);
            v*=decay;
            beta+=.5*dt*v;
        }
        if(!isfinite(beta)||!isfinite(alpha)) goto cleanup;
        turn(&ctx.a,alpha);
        turn(&ctx.b,beta);
        // Arc length bounds chord displacement. No unseen pair can enter
        // its physical cutoff until the sum of both bounds reaches the skin.
        if(!m || fabs(alpha-ctx.last_a)*ctx.a.radius+fabs(beta-ctx.last_b)*ctx.b.radius>=skin) {
            if(rebuild(&ctx,alpha,beta)) goto cleanup;
        }
        double E=0.,fx=0.,fy=0.,fz=0.,ta=0.,ratio=1e6;
        tb=0.;
        for(int j=0;j<ctx.size;j++) {
            Pair pair=ctx.list[j];
            const Site p=ctx.a.atoms[pair.i], q=ctx.b.atoms[pair.j];
            double u=q.x+d-p.x, w=q.z+dz-p.z, dy=q.y-p.y;
            int k=pair.k;
            double r2=u*u+dy*dy+w*w,s2=ctx.r2[k];
            if(r2>=9.*s2) continue;
            ratio=r2/s2<ratio?r2/s2:ratio;
            r2=r2<.25?.25:r2;
            const double sr=s2/r2,p6=sr*sr*sr;
            double e=e4[k]*p6*(p6-1.), scale=6.*e4[k]*p6*(2.*p6-1.)/r2;
            if(r2>2.16*2.16*s2) {
                double r=sqrt(r2),x=(r-2.16*ctx.sigma[k])/(.84*ctx.sigma[k]);
                double sw=1.-x*x*(3.-2.*x),grad=6.*x*(1.-x)/(.84*ctx.sigma[k]*r);
                scale=scale*sw+e*grad;
                e*=sw;
            }
            E+=e;
            fx+=u*scale;
            fy+=dy*scale;
            fz+=w*scale;
            ta+=(p.y*u-p.x*dy)*scale;
            tb+=(q.x*dy-q.y*u)*scale;
        }
        if(m) v+=.5*dt*tb/inertia;
        double error=(beta-start)/pb+alpha/pa;
        trace[0]=t;trace[1]=alpha;trace[2]=beta;trace[3]=v;trace[4]=error;
        trace[5]=E;trace[6]=-ta;trace[7]=tb;trace[8]=sqrt(ratio);
        trace[9]=sqrt(fx*fx+fy*fy+fz*fz)*conversion;trace[10]=useful;
        if(fabs(error)>.45 || trace[8]<.62 || m==n) {
            status=m+1;
            break;
        }
    }
cleanup:
    free(ctx.order);free(ctx.list);
    release(&ctx.a);release(&ctx.b);
    return status;
}
