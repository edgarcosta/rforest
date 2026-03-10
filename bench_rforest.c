#include <assert.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <gmp.h>
#include "rforest.h"

static inline double get_time (void)
    { struct timeval time;  gettimeofday(&time, NULL);  return time.tv_sec + time.tv_usec / 1000000.0; }

static long aplift (long ap, long p)
    { return ap > p/2 ? ap-p : ( ap < -p/2 ? ap+p : ap); }

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void run_bench(long a, long b, long N, int kappa)
{
    mpz_t *A, *V, *M, *m;
    mpz_t z, w, D;
    long i, n, *k;
    int rows = 1, dim = 3, deg = 1;
    int reps = 3;
    double times[3];

    mpz_init(D); mpz_init(w);
    mpz_set_si(w, b); mpz_mul_si(w, w, b); mpz_mul_ui(w, w, 27);
    mpz_set_si(D, a); mpz_mul_si(D, D, a); mpz_mul_si(D, D, a); mpz_mul_2exp(D, D, 2); mpz_add(D, D, w);

    // enumerate primes
    long maxn = (long)ceil(1.25506*N / log(N)) + 1;
    m = malloc(maxn * sizeof(*m));
    mpz_init_set_ui(m[0], 17);
    for (n = 1; n < maxn; n++) {
        mpz_init(m[n]); mpz_nextprime(m[n], m[n-1]);
        if (mpz_cmp_ui(m[n], N) > 0) { mpz_clear(m[n]); break; }
    }
    assert(n < maxn);

    // transition matrix
    M = malloc((deg+1)*dim*dim*sizeof(*M));
    for (i = 0; i < (deg+1)*dim*dim; i++) mpz_init(M[i]);
    mpz_set_ui(M[4], 3);
    mpz_set_si(M[5], -2);
    mpz_set_si(M[7], 2*b);
    mpz_set_si(M[15], 2*b);
    mpz_set_si(M[16], a);
    mpz_set_si(M[17], -2*a);

    k = malloc(n * sizeof(*k));
    for (i = 0; i < n; i++) k[i] = mpz_get_ui(m[i]);

    for (int rep = 0; rep < reps; rep++) {
        mpz_init2(z, N);
        mproduct(z, m, n);

        V = malloc(sizeof(*V)*rows*dim);
        for (i = 0; i < rows*dim; i++) mpz_init(V[i]);
        mpz_set_ui(V[dim-1], 1);
        A = malloc(sizeof(*A)*rows*dim*n);
        for (i = 0; i < n*rows*dim; i++) mpz_init(A[i]);

        double t = get_time();
        rforest(A, V, rows, M, deg, dim, m, 1, k, n, z, kappa);
        times[rep] = get_time() - t;

        // compute trace sum for correctness check on last rep
        if (rep == reps - 1) {
            long sum = 0;
            mpz_set_si(w, b);
            for (i = 0; i < n; i++) {
                long p = mpz_get_ui(m[i]);
                if (!mpz_divisible_ui_p(D, p)) {
                    long ap = aplift(-mpz_kronecker_ui(w, p) * mpz_get_ui(A[3*i+2]), p);
                    sum += ap;
                }
            }
            qsort(times, reps, sizeof(double), cmp_double);
            printf("BENCH N=%ld kappa=%d time=%.3fs trace_sum=%ld\n", N, kappa, times[reps/2], sum);
        }

        for (i = 0; i < n*rows*dim; i++) mpz_clear(A[i]);
        for (i = 0; i < rows*dim; i++) mpz_clear(V[i]);
        free(A); free(V);
        mpz_clear(z);
    }

    free(k);
    for (i = 0; i < (deg+1)*dim*dim; i++) mpz_clear(M[i]);
    free(M);
    for (i = 0; i < n; i++) mpz_clear(m[i]);
    free(m);
    mpz_clear(w); mpz_clear(D);
}

int main (void)
{
    long Ns[] = {10000, 100000, 1000000};
    int kappas[] = {3, 4};

    for (int ni = 0; ni < 3; ni++)
        for (int ki = 0; ki < 2; ki++)
            run_bench(1, 1, Ns[ni], kappas[ki]);

    return 0;
}
