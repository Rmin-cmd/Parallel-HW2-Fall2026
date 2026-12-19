#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <omp.h>

#define VALIDATION_TOL 1e-10

typedef struct {
    double *grid;
    size_t k_actual;
    int selected_parallel;
} SolveResult;

static inline double update_cell(const double *old, size_t p, size_t C)
{
    return 0.25 *
        (old[p-C] + old[p+C] + old[p-1] + old[p+1]);
}

static void initialize(double *grid, size_t R, size_t C)
{
    for (size_t p = 0; p < R * C; ++p)
        grid[p] = 0.0;
    for (size_t j = 1; j < C - 1; ++j)
        grid[j] = 100.0;
}

static inline void swap_buffers(double **old, double **new)
{
    double *tmp = *old;
    *old = *new;
    *new = tmp;
}

static SolveResult solve_serial(double *old, double *new,
                                size_t R, size_t C, size_t K)
{
    for (size_t step = 0; step < K; ++step) {
        for (size_t i = 1; i < R - 1; ++i) {
            for (size_t j = 1; j < C - 1; ++j) {
                size_t p = i * C + j;
                new[p] = update_cell(old, p, C);
            }
        }
        swap_buffers(&old, &new);
    }
    SolveResult r = {old, K, 0};
    return r;
}

static SolveResult solve_basic_row(double *old, double *new,
                                   size_t R, size_t C, size_t K, int N)
{
    for (size_t step = 0; step < K; ++step) {
        #pragma omp parallel for schedule(static) num_threads(N) default(none) shared(old,new,R,C)
        for (size_t i = 1; i < R - 1; ++i) {
            for (size_t j = 1; j < C - 1; ++j) {
                size_t p = i * C + j;
                new[p] = update_cell(old, p, C);
            }
        }
        swap_buffers(&old, &new);
    }
    SolveResult r = {old, K, 1};
    return r;
}

static SolveResult solve_persistent_row(double *old, double *new,
                                        size_t R, size_t C, size_t K, int N)
{
    #pragma omp parallel num_threads(N) default(none) shared(old,new,R,C,K)
    {
        for (size_t step = 0; step < K; ++step) {
            #pragma omp for schedule(static)
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    new[p] = update_cell(old, p, C);
                }
            }

            #pragma omp single
            {
                swap_buffers(&old, &new);
            }
        }
    }
    SolveResult r = {old, K, 1};
    return r;
}

static SolveResult solve_adaptive(double *old, double *new,
                                  size_t R, size_t C, size_t K, int N,
                                  size_t threshold)
{
    size_t G = (R > C) ? R : C;
    if (G < threshold)
        return solve_serial(old, new, R, C, K);
    SolveResult r = solve_persistent_row(old, new, R, C, K, N);
    r.selected_parallel = 1;
    return r;
}

static int validate_grid(const double *grid, size_t R, size_t C)
{
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            double v = grid[i*C+j];
            if (!isfinite(v)) return 0;
            if (v < -VALIDATION_TOL || v > 100.0 + VALIDATION_TOL) return 0;
            if (i == 0 || i == R-1 || j == 0 || j == C-1) {
                double expected = (i == 0 && j > 0 && j < C-1) ? 100.0 : 0.0;
                if (v != expected) return 0;
            }
        }
    }
    return 1;
}

static double max_abs_error(const double *a, const double *b, size_t count)
{
    double m = 0.0;
    for (size_t p = 0; p < count; ++p) {
        if (!isfinite(a[p]) || !isfinite(b[p])) return INFINITY;
        double e = fabs(a[p]-b[p]);
        if (e > m) m = e;
    }
    return m;
}

static double checksum(const double *grid, size_t count)
{
    double s = 0.0;
    for (size_t p = 0; p < count; ++p) s += grid[p];
    return s;
}

static int parse_size(const char *s, size_t *v)
{
    char *end = NULL;
    errno = 0;
    unsigned long long x = strtoull(s, &end, 10);
    if (errno || !s || s == end || *end != '\0' || x > SIZE_MAX) return 0;
    *v = (size_t)x;
    return 1;
}

static int parse_int_pos(const char *s, int *v)
{
    char *end = NULL;
    errno = 0;
    long x = strtol(s, &end, 10);
    if (errno || !s || s == end || *end != '\0' || x < 1 || x > 1000000) return 0;
    *v = (int)x;
    return 1;
}

static int actual_threads(int N)
{
    int actual = 1;
    #pragma omp parallel num_threads(N) default(none) shared(actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    return actual;
}

static int dump_grid_csv(const char *path, const double *grid, size_t R, size_t C)
{
    FILE *f = fopen(path, "w");
    if (!f) return 0;
    for (size_t i=0;i<R;++i) {
        for (size_t j=0;j<C;++j) {
            if (j) fputc(',',f);
            fprintf(f,"%.17g",grid[i*C+j]);
        }
        fputc('\n',f);
    }
    return fclose(f)==0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage:\n"
        "  %s serial ROWS COLS K THREADS [options]\n"
        "  %s basic-row ROWS COLS K THREADS [options]\n"
        "  %s persistent-row ROWS COLS K THREADS [options]\n"
        "  %s adaptive ROWS COLS K THREADS THRESHOLD [options]\n"
        "Options:\n"
        "  --repeat COUNT       repeat complete simulations inside one timed measurement\n"
        "  --dump FILE          dump final grid of last repetition\n"
        "  --no-reference       skip serial reference validation\n",
        prog,prog,prog,prog);
}

int main(int argc, char **argv)
{
    if (argc < 6) { usage(argv[0]); return EXIT_FAILURE; }

    const char *version = argv[1];
    int is_serial = strcmp(version,"serial")==0;
    int is_basic = strcmp(version,"basic-row")==0;
    int is_persistent = strcmp(version,"persistent-row")==0;
    int is_adaptive = strcmp(version,"adaptive")==0;
    if (!is_serial && !is_basic && !is_persistent && !is_adaptive) {
        fprintf(stderr,"ERROR: unknown version '%s'\n",version); return EXIT_FAILURE;
    }

    size_t R,C,K;
    int N_requested;
    if (!parse_size(argv[2],&R) || !parse_size(argv[3],&C) || R<3 || C<3 ||
        !parse_size(argv[4],&K) || !parse_int_pos(argv[5],&N_requested)) {
        fprintf(stderr,"ERROR: require ROWS,COLS >= 3, K >= 0, THREADS >= 1\n");
        return EXIT_FAILURE;
    }

    size_t threshold = 0;
    int argi = 6;
    if (is_adaptive) {
        if (argc < 7 || !parse_size(argv[6],&threshold) || threshold < 3) {
            fprintf(stderr,"ERROR: adaptive requires THRESHOLD >= 3\n"); return EXIT_FAILURE;
        }
        argi = 7;
    }

    size_t repeat = 1;
    const char *dump_path = NULL;
    int use_reference = 1;
    while (argi < argc) {
        if (strcmp(argv[argi],"--repeat")==0 && argi+1<argc) {
            if (!parse_size(argv[argi+1],&repeat) || repeat<1) {
                fprintf(stderr,"ERROR: invalid repeat\n"); return EXIT_FAILURE;
            }
            argi += 2;
        } else if (strcmp(argv[argi],"--dump")==0 && argi+1<argc) {
            dump_path = argv[argi+1]; argi += 2;
        } else if (strcmp(argv[argi],"--no-reference")==0) {
            use_reference = 0; argi += 1;
        } else {
            fprintf(stderr,"ERROR: unknown/incomplete option '%s'\n",argv[argi]); return EXIT_FAILURE;
        }
    }

    size_t count = R*C;
    double *a = malloc(count*sizeof(double));
    double *b = malloc(count*sizeof(double));
    double *ra = use_reference ? malloc(count*sizeof(double)) : NULL;
    double *rb = use_reference ? malloc(count*sizeof(double)) : NULL;
    if (!a || !b || (use_reference && (!ra || !rb))) {
        fprintf(stderr,"ERROR: allocation failed\n"); free(a); free(b); free(ra); free(rb); return EXIT_FAILURE;
    }

    int N = is_serial ? 1 : N_requested;
    int N_actual = is_serial ? 1 : actual_threads(N);
    if (!is_serial && N_actual != N)
        fprintf(stderr,"WARNING: requested %d threads but runtime created %d\n",N,N_actual);

    double total = 0.0;
    SolveResult last = {NULL,0,0};
    int all_grid_ok = 1;
    for (size_t rep=0; rep<repeat; ++rep) {
        initialize(a,R,C); initialize(b,R,C);
        double t0 = omp_get_wtime();
        if (is_serial) last = solve_serial(a,b,R,C,K);
        else if (is_basic) last = solve_basic_row(a,b,R,C,K,N);
        else if (is_persistent) last = solve_persistent_row(a,b,R,C,K,N);
        else last = solve_adaptive(a,b,R,C,K,N,threshold);
        double t1 = omp_get_wtime();
        total += t1-t0;
        if (!validate_grid(last.grid,R,C)) all_grid_ok = 0;
    }

    double max_error = 0.0;
    if (use_reference && !is_serial) {
        initialize(ra,R,C); initialize(rb,R,C);
        SolveResult ref = solve_serial(ra,rb,R,C,K);
        max_error = max_abs_error(last.grid,ref.grid,count);
    }

    if (dump_path && !dump_grid_csv(dump_path,last.grid,R,C)) {
        fprintf(stderr,"ERROR: failed to write dump '%s'\n",dump_path);
        free(a);free(b);free(ra);free(rb); return EXIT_FAILURE;
    }

    if (is_adaptive && !last.selected_parallel)
        N_actual = 1;

    double time_s = total/(double)repeat;
    double updates = (double)(R-2)*(double)(C-2)*(double)K;
    double mlups = time_s > 0.0 ? updates/(1e6*time_s) : INFINITY;
    int ok = all_grid_ok && (!use_reference || is_serial || max_error <= VALIDATION_TOL);
    const char *selected = is_adaptive ? (last.selected_parallel ? "parallel" : "serial") : "NA";

    printf("version=%s\n",version);
    printf("rows=%zu\ncols=%zu\n",R,C);
    printf("K_requested=%zu\nK_actual=%zu\n",K,last.k_actual);
    printf("N_requested=%d\nN_actual=%d\n",N_requested,N_actual);
    printf("schedule=%s\n", is_serial ? "NA" : "static");
    printf("chunk=NA\ntile=NA\nmode=fixed\n");
    if (is_adaptive) printf("threshold=%zu\n",threshold); else printf("threshold=NA\n");
    printf("selected_path=%s\n",selected);
    printf("repeat=%zu\n",repeat);
    printf("time_s=%.17g\n",time_s);
    printf("MLUPS=%.17g\n",mlups);
    printf("max_error=%.17g\n",max_error);
    printf("checksum=%.17g\n",checksum(last.grid,count));
    printf("ok=%d\nstatus=%s\n",ok,ok?"OK":"FAIL");

    free(a);free(b);free(ra);free(rb);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
