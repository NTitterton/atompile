// Optional benchmark. See profile_rotation.py. Keep the original neighbor skin,
// rebuild order, atom packing, energy, force law and accumulation order intact.
static void clear_active(Rotor *r) {
    for (int i = 0; i < r->used; ++i) r->marked[r->active[i]] = 0;
    r->used = 0;
}

static void activate(Rotor *r, int idx) {
    if (r->marked[idx]) return;
    r->marked[idx] = 1;
    r->active[r->used++] = idx;
}

static void turn_active(Rotor *r, double angle) {
    const double c = cos(angle), s = sin(angle);
    for (int k = 0; k < r->used; ++k) {
        const int i = r->active[k];
        r->atoms[i].x = c*r->x0[i] - s*r->y0[i];
        r->atoms[i].y = s*r->x0[i] + c*r->y0[i];
    }
}

static int turn_neighbors(Neighbors *ctx, double a, double b, int refresh) {
    if (!refresh) {
        // Until the skin is consumed, no other atom can enter the contact loop.
        turn_active(&ctx->a, a);
        turn_active(&ctx->b, b);
        return 0;
    }
    // Restore every candidate from its original coordinates before searching.
    // No stale position is ever used as an input to the next rotation.
    turn(&ctx->a, a);
    turn(&ctx->b, b);
    if (rebuild(ctx, a, b)) return 1;
    clear_active(&ctx->a);
    clear_active(&ctx->b);
    for (int k = 0; k < ctx->size; ++k) {
        const Pair p = ctx->list[k];
        activate(&ctx->a, p.i);
        activate(&ctx->b, p.j);
    }
    return 0;
}
