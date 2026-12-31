#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <pthread.h>
#endif
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

typedef struct {
    const int32_t *x, *y, *a, *b;
    const uint8_t *t;
    uint8_t *codes;
    size_t offset, len;
    int audit;
    size_t counts[32];
    double sums[32][4];
} Job;

static void *encode(void *arg) {
    Job *job = arg;
    size_t n = job->len, offset = job->offset, lanes[4][256] = {{0}};
    const int32_t *x = job->x + offset, *y = job->y + offset;
    const int32_t *a = job->a, *b = job->b;
    const uint8_t *t = job->t + offset;
    uint8_t *restrict codes = job->codes + offset;
    for (size_t start = 0; start < n; start += 2048) {
        size_t end = start + 2048 < n ? start + 2048 : n;
        for (size_t i = start; i < end; ++i) {
            unsigned u = (x[i] >= a[0]) + (x[i] >= a[1]) + (x[i] >= a[2]);
            unsigned v = (y[i] >= b[0]) + (y[i] >= b[1]) + (y[i] >= b[2]);
            codes[i] = 2 * (4 * u + v) + t[i];
        }
        for (size_t i = start; i < end; ++i) ++lanes[i % 4][codes[i]];
    }
    for (size_t i = 0; i < 32; ++i) {
        job->counts[i] = lanes[0][i] + lanes[1][i] + lanes[2][i] + lanes[3][i];
    }
    if (!job->audit) return NULL;
    memset(job->sums, 0, sizeof(job->sums));
    for (size_t i = 0; i < n; ++i) {
        double *s = job->sums[codes[i]], u = (double)x[i] - job->x[0], v = (double)y[i] - job->y[0];
        s[0] += u;
        s[1] += v;
        s[2] += u * u;
        s[3] += v * v;
    }
    return NULL;
}

#ifdef __APPLE__
static void encode_part(void *arg, size_t j) {
    encode((Job *)arg + j);
}

typedef struct {
    Job *jobs;
    const double *lut;
    double *w;
} Output;

static void assign_part(void *arg, size_t j) {
    Output *out = arg;
    Job *job = out->jobs + j;
    for (size_t i = job->offset; i < job->offset + job->len; ++i)
        out->w[i] = out->lut[job->codes[i]];
}
#endif

static void fit(size_t n, const int32_t *restrict x, const int32_t *restrict y,
                const uint8_t *restrict t, const int32_t *a, const int32_t *b,
                uint8_t *restrict codes, double *restrict weights, double *out) {
    Job jobs[4];
#ifdef __APPLE__
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
#else
    pthread_t threads[4];
#endif
    size_t workers = n >= 131072 ? 4 : 1, block = (n + workers - 1) / workers;
    for (size_t j = 0; j < workers; ++j) {
        Job *job = jobs + j;
        job->x = x;
        job->y = y;
        job->a = a;
        job->b = b;
        job->t = t;
        job->codes = codes;
        job->offset = j * block;
        job->len = j + 1 == workers ? n - job->offset : block;
        job->audit = out != NULL;
#ifndef __APPLE__
        if (j && pthread_create(&threads[j], NULL, encode, job)) abort();
#endif
    }
#ifdef __APPLE__
    if (workers > 1) dispatch_apply_f(workers, queue, jobs, encode_part);
    else encode(jobs);
#else
    encode(jobs);
#endif
    size_t *counts = jobs[0].counts;
    double (*sums)[4] = jobs[0].sums;
    for (size_t j = 1; j < workers; ++j) {
#ifndef __APPLE__
        if (pthread_join(threads[j], NULL)) abort();
#endif
        for (int k = 0; k < 32; ++k) {
            counts[k] += jobs[j].counts[k];
            if (out) for (int l = 0; l < 4; ++l) sums[k][l] += jobs[j].sums[k][l];
        }
    }
    double lut[256] = {0};
    for (size_t k = 0; k < 32; k += 2) {
        if (counts[k] && counts[k + 1]) {
            lut[k] = (double)counts[k + 1] / counts[k];
            lut[k + 1] = 1;
        }
    }
#ifdef __APPLE__
    if (workers > 1) {
        Output output = {jobs, lut, weights};
        dispatch_apply_f(workers, queue, &output, assign_part);
    } else
#endif
    {
        for (size_t i = 0; i < n; ++i) weights[i] = lut[codes[i]];
    }
    if (!out) return;
    double raw[2][5] = {{0}}, adj[2][6] = {{0}};
    for (int i = 0; i < 32; ++i) {
        double *a = raw[i % 2], *b = adj[i % 2], w = lut[i];
        for (int j = 0; j < 4; ++j) {
            a[j] += sums[i][j];
            b[j] += sums[i][j] * w;
        }
        a[4] += counts[i];
        b[4] += counts[i] * w;
        b[5] += counts[i] * w * w;
    }
    for (int j = 0; j < 2; ++j) {
        double mean[2], var[2], weighted[2];
        for (int k = 0; k < 2; ++k) {
            double *a = raw[k], *b = adj[k];
            out[k] = b[4] * b[4] / b[5];
            mean[k] = b[j] / b[4];
            var[k] = (a[j+2] - a[j] * a[j] / a[4]) / (a[4] - 1);
            weighted[k] = (b[j+2] - b[j] * b[j] / b[4]) / (b[4] - b[5] / b[4]);
        }
        out[2 + 2*j] = (mean[1] - mean[0]) / sqrt((var[0] + var[1]) / 2);
        out[3 + 2*j] = weighted[1] / weighted[0];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    double stats[6], *out = strcmp(argv[3], "audit") == 0 ? stats : NULL;
    size_t n = strtoull(argv[1], NULL, 10), reps = strtoull(argv[2], NULL, 10);
    if (!n || !reps || n > (SIZE_MAX - 48) / 17) return 1;
    int32_t cuts[6], *x = malloc(2 * n * sizeof(int32_t));
    double *w = malloc(n * sizeof(double));
    uint8_t *t = malloc(n), *codes = malloc(n);
    if (!x || !t || !codes || !w || fread(cuts, sizeof(int32_t), 6, stdin) != 6 ||
        fread(x, sizeof(int32_t), 2 * n, stdin) != 2 * n || fread(t, 1, n, stdin) != n)
        return 2;
    for (int i = 0; i < 12; ++i) {
        double start = now();
        for (size_t r = 0; r < reps; ++r) {
            fit(n, x, x + n, t, cuts, cuts + 3, codes, w, out);
            __asm__ volatile(""::"g"(w):"memory");
        }
        double ms = (now() - start) / reps;
        if (i >= 3) fwrite(&ms, sizeof(double), 1, stdout);
    }
    fwrite(w, sizeof(double), n, stdout);
    if (out) fwrite(stats, sizeof(double), 6, stdout);
    free(codes);
    free(t);
    free(w);
    free(x);
}
