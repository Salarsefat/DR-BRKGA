/*
 * _core.c -- compiled hot loops of the `ralb` package
 * (reliability-aware load balancing of independent cloudlets on heterogeneous VMs).
 *
 * Execution model (identical to CloudSim's CloudletSchedulerSpaceShared with one PE
 * per VM and all cloudlets submitted at t = 0): every VM executes the cloudlets bound
 * to it one after another, in the order in which they appear in the global
 * submission order `order`.  A cloudlet i on VM j needs t_ij = w_i / s_j seconds.
 *
 * Metric vector (RALB_NMET = 8 entries):
 *   0 makespan            max_j CT_j
 *   1 mean response time  (1/n) sum_i C_i          (all arrivals at t = 0)
 *   2 cost                sum_i c_{v(i)} t_{i v(i)} (busy-time billing)
 *   3 failure exposure    sum_i lam_{v(i)} t_{i v(i)}
 *   4 utilization         sum_j busy_j / (m * makespan)
 *   5 degree of imbalance (busy_max - busy_min) / busy_mean
 *   6 total busy time     sum_j busy_j
 *   7 reliability         exp(-failure exposure)
 *
 * Fitness (to be minimised), selected by wt[5]:
 *   wt[5] == 0 (v2, default): F = wt0 ln(MS/MS*) + wt1 ln(RT/RT*) + wt2 ln(Cost/Cost*)
 *                                 + wt3 ln(FE/FE*) + wt4 ln(1/U)
 *   wt[5] == 1 (v1):          F = wt0 MS/MS* + wt1 RT/RT* + wt2 Cost/Cost* + wt3 FE/FE* + wt4/U
 * where MS*, RT*, Cost*, FE* are instance-level lower bounds (bnd[0..3]) and U <= 1.
 * v2 is a weighted geometric-mean (log-ratio) scalarisation: the bounds only fix the zero,
 * and a relative change of metric k carries exactly weight wt_k.
 *
 * Ready times (version 2): every function that evaluates or builds a schedule takes an
 * optional array rdy[m] of VM ready times (seconds of committed backlog at the start of
 * the batch; NULL = all zero).  VM j then starts the batch at rdy[j]: completion times,
 * makespan and the busy share used for utilisation include the backlog, whereas cost and
 * failure exposure are charged for the work of the batch only.  With rdy == NULL the
 * arithmetic is identical to version 1, so earlier results are reproduced bit for bit.
 *
 * Build: gcc -O3 -std=c11 -fPIC -shared _core.c -o _ralbcore.so -lm
 * (no -ffast-math / -march=native, so results are bit-reproducible on x86-64).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RALB_NMET 8

/* ------------------------------------------------------------------ RNG */
static inline uint64_t sm64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double u01(uint64_t *x) { return (double)(sm64(x) >> 11) * (1.0 / 9007199254740992.0); }
static inline int randint(uint64_t *x, int k) { int r = (int)(u01(x) * (double)k); return r < k ? r : k - 1; }

/* ------------------------------------------------------------ evaluation */
static double eval_core(int n, int m, const double *w, const double *s, const double *c,
                        const double *lam, const int *order, const int *assign,
                        const double *bnd, const double *wt, double *ft, double *met,
                        const double *rdy)
{
    int i, j, k;
    double sumC = 0.0, cost = 0.0, fe = 0.0;
    for (j = 0; j < m; ++j) ft[j] = rdy ? rdy[j] : 0.0;
    for (k = 0; k < n; ++k) {
        i = order[k];
        j = assign[i];
        double t = w[i] / s[j];
        ft[j] += t;
        sumC += ft[j];
        cost += c[j] * t;
        fe += lam[j] * t;
    }
    double tb = 0.0, bmax = 0.0, bmin = ft[0];
    for (j = 0; j < m; ++j) {
        double b = ft[j];
        tb += b;
        if (b > bmax) bmax = b;
        if (b < bmin) bmin = b;
    }
    double ms = bmax;
    double util = (ms > 0.0) ? tb / ((double)m * ms) : 0.0;
    double avg = tb / (double)m;
    double di = (avg > 0.0) ? (bmax - bmin) / avg : 0.0;
    double rt = sumC / (double)n;
    double fit;
    if (wt[5] != 0.0) {
        fit = wt[0] * ms / bnd[0] + wt[1] * rt / bnd[1] + wt[2] * cost / bnd[2]
            + wt[3] * fe / bnd[3] + ((util > 0.0) ? wt[4] / util : 1e300);
    } else {
        fit = wt[0] * log(ms / bnd[0]) + wt[1] * log(rt / bnd[1])
            + ((cost > 0.0 && bnd[2] > 0.0) ? wt[2] * log(cost / bnd[2]) : 0.0)
            + ((fe > 0.0 && bnd[3] > 0.0) ? wt[3] * log(fe / bnd[3]) : 0.0)
            + ((util > 0.0) ? -wt[4] * log(util) : 1e300);
    }
    if (met) {
        met[0] = ms; met[1] = rt; met[2] = cost; met[3] = fe;
        met[4] = util; met[5] = di; met[6] = tb; met[7] = exp(-fe);
    }
    return fit;
}

/* Evaluate one schedule. Returns fitness; fills met[8] if met != NULL. */
double ralb_eval(int n, int m, const double *w, const double *s, const double *c,
                 const double *lam, const int *order, const int *assign,
                 const double *bnd, const double *wt, double *met, const double *rdy)
{
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    double f = eval_core(n, m, w, s, c, lam, order, assign, bnd, wt, ft, met, rdy);
    free(ft);
    return f;
}

/* Evaluate P schedules (row-major P x n assignments) with a common submission order. */
void ralb_eval_pop(int P, int n, int m, const double *w, const double *s, const double *c,
                   const double *lam, const int *order, const int *assigns,
                   const double *bnd, const double *wt, double *fit, double *mets,
                   const double *rdy)
{
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    for (int p = 0; p < P; ++p)
        fit[p] = eval_core(n, m, w, s, c, lam, order, assigns + (size_t)p * n, bnd, wt, ft,
                           mets ? mets + (size_t)p * RALB_NMET : NULL, rdy);
    free(ft);
}

/* -------------------------------------------------- stable argsort (desc) */
static void argsort_desc(int n, const double *key, int *idx, int *tmp)
{
    int i, width;
    for (i = 0; i < n; ++i) idx[i] = i;
    for (width = 1; width < n; width *= 2) {
        for (int lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width; if (mid > n) mid = n;
            int hi = lo + 2 * width; if (hi > n) hi = n;
            int a = lo, b = mid, t = lo;
            while (a < mid && b < hi) {
                if (key[idx[a]] >= key[idx[b]]) tmp[t++] = idx[a++];
                else tmp[t++] = idx[b++];
            }
            while (a < mid) tmp[t++] = idx[a++];
            while (b < hi) tmp[t++] = idx[b++];
        }
        memcpy(idx, tmp, sizeof(int) * (size_t)n);
    }
}

/* ------------------------------------------- proposed random-key decoder
 * Key vector x (length 2n+1): priorities x[0..n-1] (higher = scheduled earlier),
 * choice keys x[n..2n-1] (position in the restricted candidate list), and a
 * threshold gene x[2n] mapped to theta in [th_lo, th_hi].
 *
 * Tasks are taken in priority order; for each task every VM gets a score:
 *   mode 0 : earliest completion time (ECT) ft_j + t_ij
 *   mode 1 : marginal increase of the fitness, linearised with the scale vector scl
 *            (scl = bounds for fitness v1; reference-schedule metrics for v2):
 *            wt0*max(0, ft_j+t_ij-M)/scl0 + wt1*(k_j+1)*t_ij/(n scl1)
 *            + wt2*c_j t_ij/scl2 + wt3*lam_j t_ij/scl3
 *            ((k_j+1)*t_ij is the exact SPT positional cost when tasks arrive
 *             in non-increasing length order, cf. Horowitz & Sahni 1976)
 *   mode 2 : mode 1 + marginal change of the utilisation term (partial-schedule scale)
 *   mode 3 : exact first-order expansion of the log-ratio fitness around the reference
 *            schedule (version 2).  Since ln(1/U) = ln m + ln MS - ln B with B the total
 *            busy time, the makespan term carries weight wt0 + wt4 and every second of
 *            busy time earns -wt4 / scl4, where scl4 is the reference total busy time:
 *            (wt0+wt4)*max(0, ft_j+t_ij-M)/scl0 + wt1*((k_j+1)*t_ij + rdy_j)/(n scl1)
 *            + wt2*c_j t_ij/scl2 + wt3*lam_j t_ij/scl3 - wt4*t_ij/scl4
 *   mode 4 : mode 3 with evolved trade-off coefficients (version 2).  The first-order
 *            coefficients are exact only near the reference schedule, so five extra keys
 *            x[2n+1..2n+5] rescale them: mu_k = mu_range^(2 x - 1) for makespan, response
 *            time, cost and failure exposure, and mu_U = 2 x for the utilisation terms
 *            (keys 0.5, 0.5, 0.5, 0.5 and 0 give mode 1; with the last key 0.5, mode 3):
 *            (wt0 mu_MS + wt4 mu_U)*dMS/scl0 + wt1 mu_RT*dRT/(n scl1) + wt2 mu_C*dC/scl2
 *            + wt3 mu_FE*dFE/scl3 - wt4 mu_U*t_ij/scl4
 * Load guard (guard != 0): a VM is eligible only if ft_j + t_ij <= max(theta*MS*, M);
 * if no VM is eligible the guard is lifted for that task.  A threshold gene above g_off
 * switches the guard off for that key vector (version 2; g_off > 1 disables this).
 * The VM is the k-th best of the restricted candidate list
 * {score <= best + tau (worst - best)}, k = floor(choice * |RCL|).
 */
static void decode_one(int n, int m, const double *w, const double *s, const double *c,
                       const double *lam, const double *bnd, const double *scl, const double *wt,
                       const double *x, double tau, double th_lo, double th_hi,
                       int guard, int mode, int *assign,
                       int *idx, int *tmp, double *ft, int *cnt, double *sc, int *elig,
                       const double *rdy, double g_off, double mu_range)
{
    argsort_desc(n, x, idx, tmp);
    const double *cho = x + n;
    double g = x[2 * n];
    if (g < 0.0) g = 0.0;
    if (g > 1.0) g = 1.0;
    if (g > g_off) guard = 0;                 /* version 2: guard-free key vectors */
    double theta = th_lo + g * (th_hi - th_lo);
    if (g_off < 1.0 && g_off > 0.0) theta = th_lo + (g / g_off) * (th_hi - th_lo);
    double psi = theta * bnd[0];
    int j;
    double M = 0.0, B = 0.0;
    for (j = 0; j < m; ++j) {
        ft[j] = rdy ? rdy[j] : 0.0;
        cnt[j] = 0;
        if (rdy) { if (rdy[j] > M) M = rdy[j]; B += rdy[j]; }
    }
    const double inv_ms = 1.0 / scl[0];
    const double inv_rt = 1.0 / ((double)n * scl[1]);
    const double inv_c = (scl[2] > 0.0) ? 1.0 / scl[2] : 0.0;
    const double inv_fe = (scl[3] > 0.0) ? 1.0 / scl[3] : 0.0;
    const double inv_tb = (mode >= 3 && scl[4] > 0.0) ? 1.0 / scl[4] : 0.0;
    double wms = (mode == 3) ? wt[0] + wt[4] : wt[0];
    double w1e = wt[1], w2e = wt[2], w3e = wt[3], w4e = wt[4];
    if (mode == 4) {                           /* evolved trade-off coefficients */
        const double *gx = x + 2 * n + 1;
        double q[5];
        for (int e = 0; e < 5; ++e) { q[e] = gx[e]; if (q[e] < 0.0) q[e] = 0.0; if (q[e] > 1.0) q[e] = 1.0; }
        const double lr = log(mu_range);
        const double mu_u = 2.0 * q[4];
        wms = wt[0] * exp((2.0 * q[0] - 1.0) * lr) + wt[4] * mu_u;
        w1e = wt[1] * exp((2.0 * q[1] - 1.0) * lr);
        w2e = wt[2] * exp((2.0 * q[2] - 1.0) * lr);
        w3e = wt[3] * exp((2.0 * q[3] - 1.0) * lr);
        w4e = wt[4] * mu_u;
    }
    const int linear = (wt[5] != 0.0);
    for (int k = 0; k < n; ++k) {
        int i = idx[k];
        int ne = 0;
        double best = INFINITY, worst = -INFINITY;
        double cap = (psi > M) ? psi : M;
        for (int pass = 0; pass < 2 && ne == 0; ++pass) {
            for (j = 0; j < m; ++j) {
                double t = w[i] / s[j];
                double fin = ft[j] + t;
                if (pass == 0 && guard && fin > cap) continue;
                double v;
                if (mode == 0) {
                    v = fin;
                } else if (mode == 4) {
                    double dms = (fin > M) ? (fin - M) : 0.0;
                    double drt = (double)(cnt[j] + 1) * t;
                    if (rdy) drt += rdy[j];
                    v = wms * dms * inv_ms + w1e * drt * inv_rt + w2e * c[j] * t * inv_c
                      + w3e * lam[j] * t * inv_fe - w4e * t * inv_tb;
                } else {
                    double dms = (fin > M) ? (fin - M) : 0.0;
                    /* the rdy == NULL branch keeps version 1's operation order, so that
                     * earlier results are reproduced bit for bit */
                    double vrt = rdy ? wt[1] * ((double)(cnt[j] + 1) * t + rdy[j]) * inv_rt
                                     : wt[1] * (double)(cnt[j] + 1) * t * inv_rt;
                    v = wms * dms * inv_ms + vrt
                      + wt[2] * c[j] * t * inv_c + wt[3] * lam[j] * t * inv_fe;
                    if (mode == 3) v -= wt[4] * t * inv_tb;
                    if (mode == 2 && B > 0.0 && M > 0.0) {
                        double Mn = (fin > M) ? fin : M;
                        if (linear) v += wt[4] * (double)m * (Mn / (B + t) - M / B);
                        else v += wt[4] * (log(Mn / M) - log((B + t) / B));
                    }
                }
                sc[j] = v;
                elig[ne++] = j;
                if (v < best) best = v;
                if (v > worst) worst = v;
            }
            if (!guard) break;
        }
        int chosen = elig[0];
        if (tau <= 0.0 || ne == 1) {
            for (int e = 1; e < ne; ++e) if (sc[elig[e]] < sc[chosen]) chosen = elig[e];
        } else {
            double lim = best + tau * (worst - best);
            int r = 0;
            for (int e = 0; e < ne; ++e) { int jj = elig[e]; if (sc[jj] <= lim) tmp[r++] = jj; }
            for (int a = 1; a < r; ++a) {           /* insertion sort by score */
                int key = tmp[a], b = a - 1;
                while (b >= 0 && sc[tmp[b]] > sc[key]) { tmp[b + 1] = tmp[b]; --b; }
                tmp[b + 1] = key;
            }
            double cv = cho[i];
            if (cv < 0.0) cv = 0.0;
            int pos = (int)(cv * (double)r);
            if (pos >= r) pos = r - 1;
            chosen = tmp[pos];
        }
        double t = w[i] / s[chosen];
        ft[chosen] += t;
        cnt[chosen] += 1;
        if (ft[chosen] > M) M = ft[chosen];
        B += t;
        assign[i] = chosen;
    }
}

void ralb_decode(int P, int n, int m, const double *w, const double *s, const double *c,
                 const double *lam, const double *bnd, const double *scl, const double *wt,
                 const double *X, int dim, double tau, double th_lo, double th_hi,
                 int guard, int mode, int *assigns, const double *rdy, double g_off,
                 double mu_range)
{
    int nm = (n > m) ? n : m;
    int *idx = (int *)malloc(sizeof(int) * (size_t)n);
    int *tmp = (int *)malloc(sizeof(int) * (size_t)nm);
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    int *cnt = (int *)malloc(sizeof(int) * (size_t)m);
    double *sc = (double *)malloc(sizeof(double) * (size_t)m);
    int *elig = (int *)malloc(sizeof(int) * (size_t)m);
    for (int p = 0; p < P; ++p)
        decode_one(n, m, w, s, c, lam, bnd, scl, wt, X + (size_t)p * dim, tau, th_lo, th_hi,
                   guard, mode, assigns + (size_t)p * n, idx, tmp, ft, cnt, sc, elig,
                   rdy, g_off, mu_range);
    free(idx); free(tmp); free(ft); free(cnt); free(sc); free(elig);
}

/* ----------------------------------------------- bottleneck local search
 * Improves `assign` in place (first improvement, random sampling of moves).
 * A move relocates one task from a source VM to another VM; a swap exchanges
 * two tasks on different VMs. The source VM is the makespan bottleneck with
 * probability p_bott, otherwise a random non-empty VM. The target VM is, with
 * probability p_guide, the VM that would complete the moved task earliest, otherwise
 * a random other VM. Every candidate evaluation counts against `budget`. trace[e]
 * receives the best fitness after the e-th evaluation (may be NULL). Returns the
 * number of evaluations used.
 */
int ralb_local_search(int n, int m, const double *w, const double *s, const double *c,
                      const double *lam, const int *order, int *assign,
                      const double *bnd, const double *wt, double *fit_io, int budget,
                      uint64_t seed, double p_bott, double p_swap, double p_guide,
                      double *trace, const double *rdy)
{
    if (budget <= 0 || m < 2 || n < 1) return 0;
    uint64_t st = seed ^ 0xA5A5A5A5DEADBEEFULL;
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    double *ft2 = (double *)malloc(sizeof(double) * (size_t)m);
    int *lst = (int *)malloc(sizeof(int) * (size_t)n);
    int *lst2 = (int *)malloc(sizeof(int) * (size_t)n);
    double cur = eval_core(n, m, w, s, c, lam, order, assign, bnd, wt, ft, NULL, rdy);
    int used = 0;
    while (used < budget) {
        int src, j, ns = 0;
        if (u01(&st) < p_bott) {
            src = 0;
            for (j = 1; j < m; ++j) if (ft[j] > ft[src]) src = j;
        } else {
            src = randint(&st, m);
        }
        for (int i = 0; i < n; ++i) if (assign[i] == src) lst[ns++] = i;
        if (ns == 0) {                       /* empty VM: fall back to bottleneck */
            src = 0;
            for (j = 1; j < m; ++j) if (ft[j] > ft[src]) src = j;
            for (int i = 0; i < n; ++i) if (assign[i] == src) lst[ns++] = i;
            if (ns == 0) {
                /* version 2: behind ready times the bottleneck can hold no task of the
                 * batch; take the busiest VM that holds one (never reached when rdy is
                 * NULL, where the bottleneck always holds a task) */
                src = -1;
                for (int i = 0; i < n; ++i) {
                    int a = assign[i];
                    if (src < 0 || ft[a] > ft[src]) src = a;
                }
                for (int i = 0; i < n; ++i) if (assign[i] == src) lst[ns++] = i;
                if (ns == 0) break;
            }
        }
        int ti = lst[randint(&st, ns)];
        int tgt;
        if (p_guide > 0.0 && u01(&st) < p_guide) {
            double bestf = INFINITY;
            tgt = (src == 0) ? 1 : 0;
            for (j = 0; j < m; ++j) {
                if (j == src) continue;
                double fj = ft[j] + w[ti] / s[j];
                if (fj < bestf) { bestf = fj; tgt = j; }
            }
        } else {
            tgt = randint(&st, m - 1);
            if (tgt >= src) tgt++;
        }
        int did_swap = 0, tj = -1;
        if (u01(&st) < p_swap) {
            int nt = 0;
            for (int i = 0; i < n; ++i) if (assign[i] == tgt) lst2[nt++] = i;
            if (nt > 0) {
                tj = lst2[randint(&st, nt)];
                assign[ti] = tgt; assign[tj] = src;
                did_swap = 1;
            }
        }
        if (!did_swap) assign[ti] = tgt;
        double f = eval_core(n, m, w, s, c, lam, order, assign, bnd, wt, ft2, NULL, rdy);
        if (f < cur - 1e-12) {
            cur = f;
            memcpy(ft, ft2, sizeof(double) * (size_t)m);
        } else {
            assign[ti] = src;
            if (did_swap) assign[tj] = tgt;
        }
        if (trace) trace[used] = cur;
        ++used;
    }
    *fit_io = cur;
    free(ft); free(ft2); free(lst); free(lst2);
    return used;
}

/* ------------------------------------- rebuilt reference (Sefati et al.)
 * Repair of a continuous wolf position x in [0, m)^n, following Sect. 3.8 of the
 * reference paper as far as it is specified:
 *   1. VM index a_i = floor(x_i);
 *   2. relative loads L_j = ft_j / max_k ft_k, threshold psi = AL + sigma (Eqs. 21, 26, 27);
 *   3. each task on an overloaded VM (ft_j > psi * max ft) is moved, by roulette, to an
 *      underloaded VM that stays under the threshold, with probability proportional to
 *      eta^alpha * R^beta * LB^gamma (Eq. 28), where R = exp(-lam_j t_ij) (Eq. 24),
 *      LB = 1 - L_j (Eq. 22) and eta = 1/(1+|x_i-(j+0.5)|) stands in for the
 *      position term of Eq. 28;
 *   4. optional time-window gate (Step 8): t_ij > maxtt_factor * w_i / s_mean gives R = 0.
 */
void ralb_ref_decode(int P, int n, int m, const double *w, const double *s, const double *lam,
                     const double *X, double alpha, double beta, double gamma,
                     double maxtt_factor, double s_mean, uint64_t seed, int *assigns,
                     const double *rdy)
{
    uint64_t st = seed ^ 0x5DEECE66DULL;
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    double *prob = (double *)malloc(sizeof(double) * (size_t)m);
    int *cand = (int *)malloc(sizeof(int) * (size_t)m);
    for (int p = 0; p < P; ++p) {
        const double *x = X + (size_t)p * n;
        int *a = assigns + (size_t)p * n;
        int i, j;
        for (j = 0; j < m; ++j) ft[j] = rdy ? rdy[j] : 0.0;
        for (i = 0; i < n; ++i) {
            int v = (int)floor(x[i]);
            if (v < 0) v = 0;
            if (v > m - 1) v = m - 1;
            a[i] = v;
            ft[v] += w[i] / s[v];
        }
        double fmax = 0.0;
        for (j = 0; j < m; ++j) if (ft[j] > fmax) fmax = ft[j];
        if (fmax <= 0.0) continue;
        double al = 0.0, sd = 0.0;
        for (j = 0; j < m; ++j) al += ft[j] / fmax;
        al /= (double)m;
        for (j = 0; j < m; ++j) { double d = ft[j] / fmax - al; sd += d * d; }
        sd = sqrt(sd / (double)m);
        double cap = (al + sd) * fmax;
        for (i = 0; i < n; ++i) {
            int j0 = a[i];
            if (ft[j0] <= cap) continue;
            int nc = 0;
            double tot = 0.0;
            for (j = 0; j < m; ++j) {
                if (j == j0) continue;
                double t = w[i] / s[j];
                if (ft[j] + t > cap) continue;
                if (maxtt_factor > 0.0 && t > maxtt_factor * w[i] / s_mean) continue;
                double R = exp(-lam[j] * t);
                double LB = 1.0 - ft[j] / fmax;
                if (LB < 1e-12) LB = 1e-12;
                double eta = 1.0 / (1.0 + fabs(x[i] - ((double)j + 0.5)));
                double pr = pow(eta, alpha) * pow(R, beta) * pow(LB, gamma);
                prob[nc] = pr; cand[nc] = j; tot += pr; ++nc;
            }
            if (nc == 0 || tot <= 0.0) continue;
            double u = u01(&st) * tot, acc = 0.0;
            int pick = cand[nc - 1];
            for (int e = 0; e < nc; ++e) { acc += prob[e]; if (u < acc) { pick = cand[e]; break; } }
            ft[j0] -= w[i] / s[j0];
            ft[pick] += w[i] / s[pick];
            a[i] = pick;
        }
    }
    free(ft); free(prob); free(cand);
}

/* ------------------------------------------------- fault-injection replay
 * Each VM fails according to a Poisson process with rate lam_j; a failure aborts the
 * running cloudlet, which restarts from scratch after `repair` seconds (no checkpoint).
 * out[3r..3r+2] = realised makespan, mean response time and number of failures of
 * replication r.
 */
void ralb_fault_sim(int n, int m, const double *w, const double *s, const double *lam,
                    const int *order, const int *assign, int reps, double repair,
                    uint64_t seed, double *out)
{
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    double *ft = (double *)malloc(sizeof(double) * (size_t)m);
    for (int r = 0; r < reps; ++r) {
        int j;
        for (j = 0; j < m; ++j) ft[j] = 0.0;
        double sumC = 0.0;
        long nfail = 0;
        for (int k = 0; k < n; ++k) {
            int i = order[k];
            j = assign[i];
            double t = w[i] / s[j], el = 0.0;
            if (lam[j] > 0.0) {
                for (int tries = 0; tries < 1000000; ++tries) {
                    double xf = -log(1.0 - u01(&st)) / lam[j];
                    if (xf >= t) { el += t; break; }
                    el += xf + repair;
                    ++nfail;
                }
            } else {
                el = t;
            }
            ft[j] += el;
            sumC += ft[j];
        }
        double ms = 0.0;
        for (j = 0; j < m; ++j) if (ft[j] > ms) ms = ft[j];
        out[3 * r] = ms;
        out[3 * r + 1] = sumC / (double)n;
        out[3 * r + 2] = (double)nfail;
    }
    free(ft);
}
