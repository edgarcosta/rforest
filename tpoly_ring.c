#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "hwmpz.h"
#include "mpzfft.h"
#include "tpoly_ring.h"

extern int hw_disable_fft;
extern int mpzfft_threads;

// Compute binomial coefficient C(n, k) for small values
static int binom(int n, int k)
{
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    int r = 1;
    for (int i = 0; i < k; i++) {
        r = r * (n - i) / (i + 1);
    }
    return r;
}

/*
  Enumerate monomials in grlex order for nvars variables, total degree < trunc.
  Store the exponent vectors and total degrees.

  For nvars variables, the monomials of total degree d form C(nvars+d-1, nvars-1) entries.
  Total count = C(nvars+trunc-1, nvars).

  We store exponent vectors in a temporary array for building the convolution table,
  and permanently store the degree of each monomial.
*/

// Compare exponent vectors lexicographically (for sorting within same degree)
static int expvec_cmp(const void *a, const void *b, void *arg)
{
    int nvars = *(int *)arg;
    const int *ea = (const int *)a;
    const int *eb = (const int *)b;
    for (int i = 0; i < nvars; i++) {
        if (ea[i] != eb[i]) return ea[i] - eb[i];
    }
    return 0;
}

// Recursive enumeration of monomials with total degree exactly d
static int enumerate_degree(int *exps, int nvars, int d, int *partial, int var, int remaining)
{
    if (var == nvars - 1) {
        memcpy(exps, partial, nvars * sizeof(int));
        exps[nvars - 1] = remaining;
        return 1;
    }
    int count = 0;
    for (int e = remaining; e >= 0; e--) {
        partial[var] = e;
        count += enumerate_degree(exps + count * nvars, nvars, d, partial, var + 1, remaining - e);
    }
    return count;
}

// Look up index of exponent vector in sorted list (binary search within degree group)
static int find_monomial(int *all_exps, int *degree_start, int *degree_count,
                         int nvars, int *exp, int deg)
{
    int base = degree_start[deg];
    int n = degree_count[deg];
    // Linear search (monomials are small)
    for (int i = 0; i < n; i++) {
        int *e = all_exps + (base + i) * nvars;
        int match = 1;
        for (int v = 0; v < nvars; v++) {
            if (e[v] != exp[v]) { match = 0; break; }
        }
        if (match) return base + i;
    }
    return -1; // should not happen
}

tpoly_ring *tpoly_ring_init(int nvars, int trunc)
{
    assert(nvars >= 0 && trunc >= 1);

    tpoly_ring *ring = malloc(sizeof(tpoly_ring));
    ring->nvars = nvars;
    ring->trunc = trunc;
    ring->nmonomials = binom(nvars + trunc - 1, nvars);

    int nm = ring->nmonomials;

    // Allocate degree array
    ring->degree = malloc(nm * sizeof(int));

    if (nvars == 0) {
        // Scalar case: one monomial of degree 0
        ring->degree[0] = 0;
        ring->conv_offsets = calloc(nm + 1, sizeof(int));
        ring->conv_offsets[1] = 1;
        ring->conv_pairs = malloc(sizeof(int[2]));
        ring->conv_pairs[0][0] = 0;
        ring->conv_pairs[0][1] = 0;
        ring->total_pairs = 1;
        return ring;
    }

    // Enumerate all monomials by degree
    // First count per degree
    int *degree_count = calloc(trunc, sizeof(int));
    int *degree_start = calloc(trunc, sizeof(int));
    for (int d = 0; d < trunc; d++) {
        degree_count[d] = binom(nvars + d - 1, nvars - 1);
        degree_start[d] = (d == 0) ? 0 : degree_start[d-1] + degree_count[d-1];
    }

    // Enumerate exponent vectors
    int *all_exps = malloc(nm * nvars * sizeof(int));
    int *partial = calloc(nvars, sizeof(int));
    for (int d = 0; d < trunc; d++) {
        int base = degree_start[d];
        enumerate_degree(all_exps + base * nvars, nvars, d, partial, 0, d);
    }
    free(partial);

    // Fill degree array
    for (int d = 0; d < trunc; d++) {
        for (int i = 0; i < degree_count[d]; i++) {
            ring->degree[degree_start[d] + i] = d;
        }
    }

    // Build convolution table
    // For each output monomial gamma (index g), find all pairs (a, b) with
    // exponent(a) + exponent(b) = exponent(g) and deg(a) + deg(b) = deg(g)
    // (i.e., both a and b have total degree < trunc)

    // First pass: count pairs per output
    ring->conv_offsets = malloc((nm + 1) * sizeof(int));
    ring->conv_offsets[0] = 0;

    int total = 0;
    int *exp_sum = malloc(nvars * sizeof(int));
    for (int g = 0; g < nm; g++) {
        int dg = ring->degree[g];
        int *eg = all_exps + g * nvars;
        int count = 0;
        // Iterate over all monomials a with deg(a) <= dg
        for (int da = 0; da <= dg; da++) {
            int db = dg - da;
            for (int ia = 0; ia < degree_count[da]; ia++) {
                int a = degree_start[da] + ia;
                int *ea = all_exps + a * nvars;
                // Check if eg - ea >= 0 componentwise
                int valid = 1;
                for (int v = 0; v < nvars; v++) {
                    exp_sum[v] = eg[v] - ea[v];
                    if (exp_sum[v] < 0) { valid = 0; break; }
                }
                if (valid) {
                    // Find monomial index for exp_sum (should have degree db)
                    int b = find_monomial(all_exps, degree_start, degree_count, nvars, exp_sum, db);
                    if (b >= 0) count++;
                }
            }
        }
        ring->conv_offsets[g + 1] = ring->conv_offsets[g] + count;
        total += count;
    }
    ring->total_pairs = total;

    // Second pass: fill pairs
    ring->conv_pairs = malloc(total * sizeof(int[2]));
    for (int g = 0; g < nm; g++) {
        int dg = ring->degree[g];
        int *eg = all_exps + g * nvars;
        int idx = ring->conv_offsets[g];
        for (int da = 0; da <= dg; da++) {
            int db = dg - da;
            for (int ia = 0; ia < degree_count[da]; ia++) {
                int a = degree_start[da] + ia;
                int *ea = all_exps + a * nvars;
                int valid = 1;
                for (int v = 0; v < nvars; v++) {
                    exp_sum[v] = eg[v] - ea[v];
                    if (exp_sum[v] < 0) { valid = 0; break; }
                }
                if (valid) {
                    int b = find_monomial(all_exps, degree_start, degree_count, nvars, exp_sum, db);
                    if (b >= 0) {
                        ring->conv_pairs[idx][0] = a;
                        ring->conv_pairs[idx][1] = b;
                        idx++;
                    }
                }
            }
        }
    }

    free(exp_sum);
    free(all_exps);
    free(degree_count);
    free(degree_start);

    return ring;
}

void tpoly_ring_clear(tpoly_ring *ring)
{
    free(ring->degree);
    free(ring->conv_offsets);
    free(ring->conv_pairs);
    free(ring);
}

// Set element to multiplicative identity: coeff 0 (degree 0 monomial = 1) = 1, rest = 0
void tpoly_set_one(mpz_t *M, int d, tpoly_ring *ring)
{
    (void)d;
    int nm = ring->nmonomials;
    for (int i = 0; i < nm; i++) mpz_set_zero(M[i]);
    mpz_set_one(M[0]);  // degree-0 monomial is always index 0
}

// Truncated multivariate convolution: c[gamma] = sum_{alpha+beta=gamma} a[alpha]*b[beta]
void tpoly_mult_naive(mpz_t *c, mpz_t *a, mpz_t *b, tpoly_ring *ring, mpz_t w)
{
    int nm = ring->nmonomials;
    for (int g = 0; g < nm; g++) {
        int start = ring->conv_offsets[g];
        int end = ring->conv_offsets[g + 1];
        if (start == end) {
            mpz_set_zero(c[g]);
            continue;
        }
        mpz_mul(c[g], a[ring->conv_pairs[start][0]], b[ring->conv_pairs[start][1]]);
        for (int p = start + 1; p < end; p++) {
            mpz_addmul(c[g], a[ring->conv_pairs[p][0]], b[ring->conv_pairs[p][1]]);
        }
    }
}

// Row-vector times ring element: C[i*d + gamma] = sum_{alpha+beta=gamma} A[i*d + alpha] * B[beta]
// Here d = ring->nmonomials (the "dimension" passed to rforest is such that msize(d) = nm)
// A and C have r*d entries, B has d entries
void tpoly_rmult_naive(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w)
{
    (void)d;
    int nm = ring->nmonomials;
    for (int row = 0; row < r; row++) {
        mpz_t *Arow = A + row * nm;
        mpz_t *Crow = C + row * nm;
        for (int g = 0; g < nm; g++) {
            int start = ring->conv_offsets[g];
            int end = ring->conv_offsets[g + 1];
            if (start == end) {
                mpz_set_zero(Crow[g]);
                continue;
            }
            mpz_mul(Crow[g], Arow[ring->conv_pairs[start][0]], B[ring->conv_pairs[start][1]]);
            for (int p = start + 1; p < end; p++) {
                mpz_addmul(Crow[g], Arow[ring->conv_pairs[p][0]], B[ring->conv_pairs[p][1]]);
            }
        }
    }
}

// Evaluate polynomial ring element at integer x
// M has nm*(deg+1) entries (polynomial in k with ring element coefficients)
// Y has nm entries: Y[i] = sum_j M[j*nm + i] * x^j
void tpoly_eval_si(mpz_t *Y, mpz_t *M, int d, int deg, long x, mpz_t *w, tpoly_ring *ring)
{
    (void)d;
    int nm = ring->nmonomials;
    // Compute powers of x
    mpz_set_one(w[0]); mpz_set_si(w[1], x);
    for (int i = 2; i <= deg; i++) mpz_mul_si(w[i], w[i-1], x);
    // Evaluate each coefficient
    for (int i = 0; i < nm; i++) {
        mpz_set(Y[i], M[i]);  // constant term (j=0)
        for (int j = 1; j <= deg; j++) {
            mpz_addmul(Y[i], M[j * nm + i], w[j]);
        }
    }
}

// Modular reduction (uniform, no graded precision for now)
void tpoly_mod(mpz_t *A, mpz_t *B, long n, mpz_t m, tpoly_ring *ring)
{
    (void)ring;
    mpz_vec_mod(A, B, n, m);
}

void tpoly_mod_hard(mpz_t *A, mpz_t *B, long n, mpz_t m, tpoly_ring *ring)
{
    (void)ring;
    mpz_vec_mod_naive(A, B, n, m);
}

// --- FFT multiply ---

static size_t tpoly_product_max_bits(mpz_t *A, mpz_t *B, int d)
{
    size_t m = 0, n;
    for (int i = 0; i < d; i++) { n = mpz_size(A[i]); if (n > m) m = n; }
    for (int i = 0; i < d; i++) { n = mpz_size(B[i]); if (n > m) m = n; }
    return GMP_NUMB_BITS * (2 * m + 1);
}

// FFT truncated convolution: C = A * B in the ring
void tpoly_mult_fft(mpz_t *C, mpz_t *A, mpz_t *B, tpoly_ring *ring, mpz_t w)
{
    int d = ring->nmonomials;
    // Find max number of terms in any convolution sum (for params init)
    int max_terms = 0;
    for (int g = 0; g < d; g++) {
        int t = ring->conv_offsets[g + 1] - ring->conv_offsets[g];
        if (t > max_terms) max_terms = t;
    }

    mpzfft_params_t params;
    mpzfft_params_init(&params, tpoly_product_max_bits(A, B, d), max_terms,
                       4, params.moduli);

    // Need to get moduli from hw_mpz_setup context. We access the static moduli
    // through the existing init path. We'll initialize params properly.
    // Actually, we need the zz_moduli. Let's use the same approach as mpz_rmatrix_mult_fft.
    // The problem is zz_moduli is static in hwmpz.c. Let's use the mpzfft API directly.

    // Re-init properly: we need the global moduli. The mpzfft functions expect
    // hw_mpz_setup() to have been called. Let's use the same pattern.
    extern zz_moduli_t *_tpoly_get_moduli(void);
    zz_moduli_t *moduli = _tpoly_get_moduli();

    mpzfft_params_init(&params, tpoly_product_max_bits(A, B, d), max_terms, 4, moduli);

    // Forward FFT all d entries of A and B
    mpzfft_t *AT = hw_malloc(d * sizeof(mpzfft_t));
    mpzfft_t *BT = hw_malloc(d * sizeof(mpzfft_t));
    for (int i = 0; i < d; i++) {
        mpzfft_init(AT[i], &params); mpzfft_fft(AT[i], A[i], mpzfft_threads);
        mpzfft_init(BT[i], &params); mpzfft_fft(BT[i], B[i], mpzfft_threads);
    }

    // Truncated convolution in FFT domain
    mpzfft_tconv(AT, AT, BT, ring->conv_offsets, ring->conv_pairs, d, mpzfft_threads);

    // Inverse FFT and cleanup
    for (int i = 0; i < d; i++) mpzfft_clear(BT[i]);
    for (int i = 0; i < d; i++) { mpzfft_ifft(C[i], AT[i], mpzfft_threads); mpzfft_clear(AT[i]); }

    hw_free(AT, d * sizeof(mpzfft_t));
    hw_free(BT, d * sizeof(mpzfft_t));
    mpzfft_params_clear(&params);
}

// FFT row-vector times ring element
void tpoly_rmult_fft(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w)
{
    int nm = ring->nmonomials;
    int max_terms = 0;
    for (int g = 0; g < nm; g++) {
        int t = ring->conv_offsets[g + 1] - ring->conv_offsets[g];
        if (t > max_terms) max_terms = t;
    }

    // Estimate max bits across all entries
    size_t maxsz = 0;
    for (int i = 0; i < r * nm; i++) { size_t s = mpz_size(A[i]); if (s > maxsz) maxsz = s; }
    for (int i = 0; i < nm; i++) { size_t s = mpz_size(B[i]); if (s > maxsz) maxsz = s; }
    size_t bits = GMP_NUMB_BITS * (2 * maxsz + 1);

    extern zz_moduli_t *_tpoly_get_moduli(void);
    zz_moduli_t *moduli = _tpoly_get_moduli();

    mpzfft_params_t params;
    mpzfft_params_init(&params, bits, max_terms, 4, moduli);

    // Forward FFT the B entries
    mpzfft_t *BT = hw_malloc(nm * sizeof(mpzfft_t));
    for (int i = 0; i < nm; i++) {
        mpzfft_init(BT[i], &params); mpzfft_fft(BT[i], B[i], mpzfft_threads);
    }

    // For each row, forward FFT, convolve, inverse FFT
    mpzfft_t *AT = hw_malloc(nm * sizeof(mpzfft_t));
    for (int row = 0; row < r; row++) {
        for (int i = 0; i < nm; i++) {
            mpzfft_init(AT[i], &params);
            mpzfft_fft(AT[i], A[row * nm + i], mpzfft_threads);
        }
        mpzfft_tconv(AT, AT, BT, ring->conv_offsets, ring->conv_pairs, nm, mpzfft_threads);
        for (int i = 0; i < nm; i++) {
            mpzfft_ifft(C[row * nm + i], AT[i], mpzfft_threads);
            mpzfft_clear(AT[i]);
        }
    }

    for (int i = 0; i < nm; i++) mpzfft_clear(BT[i]);
    hw_free(AT, nm * sizeof(mpzfft_t));
    hw_free(BT, nm * sizeof(mpzfft_t));
    mpzfft_params_clear(&params);
}

// Dispatch: naive vs FFT based on entry sizes
void tpoly_mult(mpz_t *C, mpz_t *A, mpz_t *B, tpoly_ring *ring, mpz_t w)
{
    int d = ring->nmonomials;
    if (d == 1) { mpz_mul(C[0], A[0], B[0]); return; }
    long total = mpz_vec_total_size(A, d) + mpz_vec_total_size(B, d);
    // Use FFT crossover heuristic similar to matrix multiply
    long crossover = d * (long)mpz_mat_fft_crossover(d);
    if (!hw_disable_fft && total > crossover) {
        tpoly_mult_fft(C, A, B, ring, w);
    } else {
        tpoly_mult_naive(C, A, B, ring, w);
    }
}

void tpoly_rmult(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w)
{
    int nm = ring->nmonomials;
    if (nm == 1) { for (int i = 0; i < r; i++) mpz_mul(C[i], A[i], B[0]); return; }
    long total = mpz_vec_total_size(A, r * nm) + mpz_vec_total_size(B, nm);
    long crossover = (r + nm) * nm * (long)mpz_mat_fft_crossover(nm);
    if (!hw_disable_fft && total > crossover) {
        tpoly_rmult_fft(C, A, r, B, d, ring, w);
    } else {
        tpoly_rmult_naive(C, A, r, B, d, ring, w);
    }
}

// --- rforest_ops wrappers (opaque void* elements) ---

typedef struct {
    tpoly_ring *ring;
    int rows;
    int mn;          /* ring->nmonomials */
    int sn;          /* rows * mn */
    mpz_t w;         /* workspace for mult/rmult */
    mpz_t *eval_w;   /* workspace for eval_si */
    int eval_w_cap;
} tpoly_ctx;

static void *tpoly_ops_m_alloc(void *vctx)
{
    tpoly_ctx *c = vctx;
    return mpz_vec_alloc_and_init(c->mn);
}

static void tpoly_ops_m_free(void *M, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_clear_and_free(M, c->mn);
}

static void tpoly_ops_m_copy(void *dst, const void *src, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_set(dst, (mpz_t*)src, c->mn);
}

static void tpoly_ops_m_set_one(void *M, void *vctx)
{
    tpoly_ctx *c = vctx;
    tpoly_set_one(M, 0, c->ring);
}

static void tpoly_ops_m_mul(void *C, const void *A, const void *B, void *vctx)
{
    tpoly_ctx *c = vctx;
    tpoly_mult(C, (mpz_t*)A, (mpz_t*)B, c->ring, c->w);
}

static void tpoly_ops_m_eval(void *Y, const void *M_poly, int deg, long x, void *vctx)
{
    tpoly_ctx *c = vctx;
    if (deg + 1 > c->eval_w_cap) {
        if (c->eval_w) mpz_vec_clear_and_free(c->eval_w, c->eval_w_cap);
        c->eval_w = mpz_vec_alloc_and_init(deg + 1);
        c->eval_w_cap = deg + 1;
    }
    tpoly_eval_si(Y, (mpz_t*)M_poly, 0, deg, x, c->eval_w, c->ring);
}

static void tpoly_ops_m_reduce(void *A, const void *B, mpz_t m, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_mod(A, (mpz_t*)B, c->mn, m);
}

static void ***tpoly_ops_m_tree_alloc(int ell, void *vctx)
{
    tpoly_ctx *c = vctx;
    return rforest_mpz_tree_alloc(ell, c->mn);
}

static void tpoly_ops_m_tree_free(void ***tree, int ell, void *vctx)
{
    tpoly_ctx *c = vctx;
    rforest_mpz_tree_free(tree, ell, c->mn);
}

static void *tpoly_ops_s_alloc(void *vctx)
{
    tpoly_ctx *c = vctx;
    return mpz_vec_alloc_and_init(c->sn);
}

static void tpoly_ops_s_free(void *S, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_clear_and_free(S, c->sn);
}

static void tpoly_ops_s_copy(void *dst, const void *src, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_set(dst, (mpz_t*)src, c->sn);
}

static void tpoly_ops_s_act(void *C, const void *S, const void *M, void *vctx)
{
    tpoly_ctx *c = vctx;
    tpoly_rmult(C, (mpz_t*)S, c->rows, (mpz_t*)M, 0, c->ring, c->w);
}

static void tpoly_ops_s_reduce(void *A, const void *B, mpz_t m, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_mod(A, (mpz_t*)B, c->sn, m);
}

static void tpoly_ops_s_reduce_hard(void *A, const void *B, mpz_t m, void *vctx)
{
    tpoly_ctx *c = vctx;
    mpz_vec_mod_naive(A, (mpz_t*)B, c->sn, m);
}

static void ***tpoly_ops_s_tree_alloc(int ell, void *vctx)
{
    tpoly_ctx *c = vctx;
    return rforest_mpz_tree_alloc(ell, c->sn);
}

static void tpoly_ops_s_tree_free(void ***tree, int ell, void *vctx)
{
    tpoly_ctx *c = vctx;
    rforest_mpz_tree_free(tree, ell, c->sn);
}

void rforest_ops_tpoly_init(rforest_ops *ops, int nvars, int trunc, int rows)
{
    tpoly_ctx *c = malloc(sizeof(tpoly_ctx));
    c->ring = tpoly_ring_init(nvars, trunc);
    c->rows = rows;
    c->mn = c->ring->nmonomials;
    c->sn = rows * c->mn;
    mpz_init(c->w);
    c->eval_w = NULL;
    c->eval_w_cap = 0;

    ops->ctx = c;
    ops->m_alloc = tpoly_ops_m_alloc;
    ops->m_free = tpoly_ops_m_free;
    ops->m_copy = tpoly_ops_m_copy;
    ops->m_set_one = tpoly_ops_m_set_one;
    ops->m_mul = tpoly_ops_m_mul;
    ops->m_eval = tpoly_ops_m_eval;
    ops->m_reduce = tpoly_ops_m_reduce;
    ops->m_tree_alloc = tpoly_ops_m_tree_alloc;
    ops->m_tree_free = tpoly_ops_m_tree_free;
    ops->s_alloc = tpoly_ops_s_alloc;
    ops->s_free = tpoly_ops_s_free;
    ops->s_copy = tpoly_ops_s_copy;
    ops->s_act = tpoly_ops_s_act;
    ops->s_reduce = tpoly_ops_s_reduce;
    ops->s_reduce_hard = tpoly_ops_s_reduce_hard;
    ops->s_tree_alloc = tpoly_ops_s_tree_alloc;
    ops->s_tree_free = tpoly_ops_s_tree_free;
}

void rforest_ops_tpoly_clear(rforest_ops *ops)
{
    tpoly_ctx *c = (tpoly_ctx *)ops->ctx;
    mpz_clear(c->w);
    if (c->eval_w) mpz_vec_clear_and_free(c->eval_w, c->eval_w_cap);
    tpoly_ring_clear(c->ring);
    free(c);
    ops->ctx = NULL;
}
