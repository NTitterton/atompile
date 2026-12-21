// Gear motion with a sampled speed controller or a fixed schedule of motor gains.
// All gear and contact units match coupled.c. Each gain is held through both
// impulses. The last trace column is the gain for the step starting at that row.
#include "chain.c"

int governed_pair(int na, const double *a, int nb, const double *b, const double *p,
                  int n, int stride, int period, const double *profile, double *out) {
    if (na < 1 || na > 1000000 || nb < 1 || nb > 1000000 || n < 1 || n > 6000000 ||
        stride < 1 || stride > n || n % stride || period < 0 || period > n / stride)
        return -1;
    for (int i = 0; i < 23; ++i) if (!isfinite(p[i])) return -1;
    const double d = p[0], pa = p[3], pb = p[4], b0 = p[5], dt = p[7];
    const double ia = p[8], ib = p[9], drag = p[10], motor = p[11];
    const double mass = p[14], k = p[15], damp = p[16], stroke = p[17];
    const double ua = p[18], ub = p[19], bias = p[20], speed = p[21], relative = p[22];
    if (d <= 2*stroke || stroke <= 0 || p[2] < .95 || p[2] > 1.05 || pa <= 0 || pb <= 0 ||
        dt <= 0 || ia <= 0 || ib <= 0 || mass <= 0 || k < 0 || drag <= 0 || drag > 1 ||
        damp <= 0 || damp > 1 || ua == 0 || ub == 0 || bias <= 0 || bias > 1.5 ||
        speed < 0 || relative < 0) return -1;
    for (int j = 0; j < period; ++j)
        if (!isfinite(profile[j]) || profile[j] < 0 || profile[j] > 1.5) return -1;

    Neighbors g = {0};
    int count = -2;
    if (link_init(&g, na, a, nb, b, d - (k ? 2*stroke : 0), p[1], p[2])) goto done;
    double alpha = 0., beta = b0 + pb*p[6], wa = p[12], wb = p[13], x = 0., v = 0.;
    double ta = 0., tb = 0., fx = 0., work = 0., heat = 0., last = 0.;
    double torque = motor, gain = bias;
    for (int i = 0; i <= n; ++i, out += 18) {
        if (i) {
            wa += .5*dt*(ta+torque)/ia;
            wb += .5*dt*tb/ib;
            if (k) v += .5*dt*(fx-k*x)/mass;
            alpha += dt*wa;
            beta += .5*dt*wb;
            x += .5*dt*v;
            work += .5*ib*wb*wb*(1.-drag*drag);
            heat += .5*mass*v*v*(1.-damp*damp);
            wb *= drag;
            v *= damp;
            beta += .5*dt*wb;
            x += .5*dt*v;
        }
        if (!isfinite(alpha) || !isfinite(beta) || !isfinite(x)) goto done;
        if (fabs(x) > 2*stroke) {
            count = -3;
            break;
        }
        g.span = d + x;
        const double motion = g.a.radius*fabs(alpha-g.last_a)
                            + g.b.radius*fabs(beta-g.last_b) + fabs(x-last);
        const int fresh = i == 0 || motion >= skin;
        if (contact_link(&g, alpha, beta, fresh, out+6)) goto done;
        if (fresh) last = x;
        fx = out[7];
        ta = out[10];
        tb = out[11];
        if (i) {
            wa += .5*dt*(ta+torque)/ia;
            wb += .5*dt*tb/ib;
            if (k) v += .5*dt*(fx-k*x)/mass;
        }
        out[0] = i*dt; out[1] = alpha; out[2] = beta; out[3] = wa; out[4] = wb;
        out[5] = work; out[13] = alpha/pa + (beta-b0)/pb;
        out[14] = x; out[15] = v; out[16] = heat;
        if (fabs(out[13]) > .45 || out[12] < .62 || fabs(x) > stroke || i == n) {
            out[17] = 0.;
            count = i+1;
            break;
        }
        if (!(i % stride)) {
            if (period) {
                gain = profile[(i/stride) % period];
            } else {
                const double u = wa/ua, vout = wb/ub;
                gain = bias + speed*(1.-u) + relative*(vout-u);
                if (!isfinite(gain)) goto done;
                gain = fmin(1.5, fmax(0., gain));
            }
            torque = motor*(gain/bias);
        }
        out[17] = gain;
    }
done:
    link_free(&g);
    return count;
}
