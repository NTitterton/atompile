// CPU contraction of a sparse 16-bin atomic basis. No neighbor feature expansion.
// A = [n, channels, 16], G = [n, width, 16, 4], H = [n, channels, 16, 4].
// H[i,d,l,t] = sum_k A[neighbors[i,k],d,l] * G[i,k,l,t].
// Accumulate in neighbor order. Use the same ordering for the transpose.
#include <stddef.h>
#include <stdint.h>

static int check(int n, int width, int channels, const int32_t *neighbors) {
    if (n <= 0 || n > 100000 || width <= 0 || width > 2048 ||
        channels <= 0 || channels > 128 || !neighbors) return 1;
    for (int i = 0; i < n*width; ++i)
        if (neighbors[i] < 0 || neighbors[i] >= n) return 1;
    return 0;
}

int environment_sum(int n, int width, int channels, const int32_t *neighbors,
                    const float *a, const float *g, float *restrict h) {
    if (!a || !g || !h || check(n, width, channels, neighbors)) return 1;
    const size_t stride = (size_t)channels*16;
    for (int i = 0; i < n; ++i, h += stride*4) {
        for (int k = 0; k < width; ++k, ++neighbors, g += 64) {
            const float *src = a + stride*(size_t)*neighbors;
            for (int d = 0; d < channels; ++d) {
                float *dst = h + d*64;
                for (int l = 0; l < 16; ++l) {
                    float scale = src[d*16+l];
                    for (int t = 0; t < 4; ++t)
                        dst[4*l+t] += scale*g[4*l+t];
                }
            }
        }
    }
    return 0;
}

int environment_vjp(int n, int width, int channels, const int32_t *neighbors,
                    const float *a, const float *g, const float *dh,
                    float *restrict da, float *restrict dg) {
    if (!a || !g || !dh || !da || !dg || check(n, width, channels, neighbors)) return 1;
    const size_t stride = (size_t)channels*16;
    for (int i = 0; i < n; ++i, dh += stride*4) {
        for (int k = 0; k < width; ++k, ++neighbors, g += 64, dg += 64) {
            const size_t j = stride*(size_t)*neighbors;
            const float *src = a + j;
            float *dst = da + j;
            for (int d = 0; d < channels; ++d) {
                const float *grad = dh + 64*d;
                for (int l = 0; l < 16; ++l) {
                    float scale = src[d*16+l], sum = 0.f;
                    for (int t = 0; t < 4; ++t) {
                        float s = grad[4*l+t];
                        dg[4*l+t] += s*scale;
                        sum += s*g[4*l+t];
                    }
                    dst[d*16+l] += sum;
                }
            }
        }
    }
    return 0;
}
