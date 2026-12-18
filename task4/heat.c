#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#include <omp.h>

#define VALIDATION_TOL 1e-10
#define MAX_CONVERGENCE_STEPS 2000u

typedef struct {
    double *grid;
    size_t k_actual;
    double final_residual;
    int converged;
} ConvResult;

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

static ConvResult solve_serial_convergence(
    double *old, double *new,
    size_t R, size_t C, double tol,
    double *trace)
{
    ConvResult result = {old, 0, 0.0, 0};

    for (size_t k = 0; k < MAX_CONVERGENCE_STEPS; ++k) {
        double residual = 0.0;

        for (size_t i = 1; i < R - 1; ++i) {
            for (size_t j = 1; j < C - 1; ++j) {
                size_t p = i * C + j;
                double value = update_cell(old, p, C);
                new[p] = value;
                double diff = fabs(value - old[p]);
                if (diff > residual)
                    residual = diff;
            }
        }

        swap_buffers(&old, &new);
        result.k_actual++;
        result.final_residual = residual;
        if (trace)
            trace[result.k_actual - 1] = residual;

        if (residual <= tol) {
            result.converged = 1;
            break;
        }
    }

    result.grid = old;
    return result;
}

static ConvResult solve_critical_convergence(
    double *old, double *new,
    size_t R, size_t C, double tol, int N,
    double *trace)
{
    double residual = 0.0;
    double final_residual = 0.0;
    size_t k_actual = 0;
    int stop = 0;
    int converged = 0;

    #pragma omp parallel default(none) \
        shared(old, new, R, C, tol, N, trace, residual, final_residual, k_actual, stop, converged) \
        num_threads(N)
    {
        for (size_t k = 0; k < MAX_CONVERGENCE_STEPS; ++k) {
            #pragma omp single
            residual = 0.0;

            double local_max = 0.0;

            #pragma omp for schedule(static) nowait
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    double value = update_cell(old, p, C);
                    new[p] = value;
                    double diff = fabs(value - old[p]);
                    if (diff > local_max)
                        local_max = diff;
                }
            }

            #pragma omp critical(task4_residual_merge)
            {
                if (local_max > residual)
                    residual = local_max;
            }

            #pragma omp barrier

            #pragma omp single
            {
                swap_buffers(&old, &new);
                k_actual++;
                final_residual = residual;
                if (trace)
                    trace[k_actual - 1] = residual;
                stop = (residual <= tol);
                converged = stop ? 1 : 0;
            }

            if (stop)
                break;
        }
    }

    ConvResult result = {old, k_actual, final_residual, converged};
    return result;
}

static ConvResult solve_reduction_convergence(
    double *old, double *new,
    size_t R, size_t C, double tol, int N,
    double *trace)
{
    double residual = 0.0;
    double final_residual = 0.0;
    size_t k_actual = 0;
    int stop = 0;
    int converged = 0;

    #pragma omp parallel default(none) \
        shared(old, new, R, C, tol, N, trace, residual, final_residual, k_actual, stop, converged) \
        num_threads(N)
    {
        for (size_t k = 0; k < MAX_CONVERGENCE_STEPS; ++k) {
            #pragma omp single
            residual = 0.0;

            #pragma omp for schedule(static) reduction(max:residual)
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    double value = update_cell(old, p, C);
                    new[p] = value;
                    double diff = fabs(value - old[p]);
                    if (diff > residual)
                        residual = diff;
                }
            }

            #pragma omp single
            {
                swap_buffers(&old, &new);
                k_actual++;
                final_residual = residual;
                if (trace)
                    trace[k_actual - 1] = residual;
                stop = (residual <= tol);
                converged = stop ? 1 : 0;
            }

            if (stop)
                break;
        }
    }

    ConvResult result = {old, k_actual, final_residual, converged};
    return result;
}

static int validate_grid(const double *grid, size_t R, size_t C)
{
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            double value = grid[i * C + j];

            if (!isfinite(value))
                return 0;

            if (value < -VALIDATION_TOL || value > 100.0 + VALIDATION_TOL)
                return 0;

            if (i == 0 || i == R - 1 || j == 0 || j == C - 1) {
                double expected =
                    (i == 0 && j > 0 && j < C - 1) ? 100.0 : 0.0;
                if (value != expected)
                    return 0;
            }
        }
    }
    return 1;
}

static double max_abs_error(const double *a, const double *b, size_t count)
{
    double max_error = 0.0;

    for (size_t p = 0; p < count; ++p) {
        if (!isfinite(a[p]) || !isfinite(b[p]))
            return INFINITY;

        double error = fabs(a[p] - b[p]);
        if (error > max_error)
            max_error = error;
    }

    return max_error;
}

static double checksum(const double *grid, size_t count)
{
    double sum = 0.0;
    for (size_t p = 0; p < count; ++p)
        sum += grid[p];
    return sum;
}

static int parse_size(const char *s, size_t *value)
{
    char *end = NULL;

    if (!s || *s < '0' || *s > '9')
        return 0;

    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);

    if (errno || *end != '\0' || v > SIZE_MAX)
        return 0;

    *value = (size_t)v;
    return 1;
}

static int parse_double_positive(const char *s, double *value)
{
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || !s || s == end || *end != '\0' || !isfinite(v) || v <= 0.0)
        return 0;
    *value = v;
    return 1;
}

static int actual_threads(int N)
{
    int actual = 1;

    #pragma omp parallel num_threads(N) default(none) shared(actual, N)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }

    return actual;
}

static int dump_grid_csv(const char *path, const double *grid, size_t R, size_t C)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return 0;

    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            if (j)
                fputc(',', f);
            fprintf(f, "%.17g", grid[i * C + j]);
        }
        fputc('\n', f);
    }

    return fclose(f) == 0;
}

static int dump_trace_csv(
    const char *path, const char *version,
    size_t R, size_t C, double tol, int N_actual,
    const double *trace, size_t k_actual)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return 0;

    fprintf(f, "version,rows,cols,tol,N_actual,timestep,residual\n");
    for (size_t k = 0; k < k_actual; ++k)
        fprintf(f, "%s,%zu,%zu,%.17g,%d,%zu,%.17g\n",
                version, R, C, tol, N_actual, k + 1, trace[k]);

    return fclose(f) == 0;
}

static ConvResult run_solver(
    const char *version,
    double *a, double *b,
    size_t R, size_t C, double tol, int N,
    double *trace)
{
    if (strcmp(version, "serial-conv") == 0)
        return solve_serial_convergence(a, b, R, C, tol, trace);
    if (strcmp(version, "critical-conv") == 0)
        return solve_critical_convergence(a, b, R, C, tol, N, trace);
    return solve_reduction_convergence(a, b, R, C, tol, N, trace);
}

static ConvResult solve_serial_fixed(
    double *old, double *new,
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

    ConvResult result = {old, K, 0.0, 0};
    return result;
}

static ConvResult solve_fixed_stencil(
    double *old, double *new,
    size_t R, size_t C, size_t K, int N)
{
    #pragma omp parallel default(none) \
        shared(old, new, R, C, K, N) \
        num_threads(N)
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

    ConvResult result = {old, K, 0.0, 0};
    return result;
}

static ConvResult solve_fixed_residual(
    double *old, double *new,
    size_t R, size_t C, size_t K, int N)
{
    double residual = 0.0;

    #pragma omp parallel default(none) \
        shared(old, new, R, C, K, N, residual) \
        num_threads(N)
    {
        for (size_t step = 0; step < K; ++step) {
            #pragma omp single
            {
                residual = 0.0;
            }

            #pragma omp for schedule(static) reduction(max:residual)
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    double value = update_cell(old, p, C);
                    new[p] = value;

                    double diff = fabs(value - old[p]);
                    if (diff > residual)
                        residual = diff;
                }
            }

            #pragma omp single
            {
                swap_buffers(&old, &new);
            }
        }
    }

    ConvResult result = {old, K, residual, 0};
    return result;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr,
            "Usage:\n"
            "  ./heat serial-conv ROWS COLS TOL THREADS [options]\n"
            "  ./heat critical-conv ROWS COLS TOL THREADS [options]\n"
            "  ./heat reduction-conv ROWS COLS TOL THREADS [options]\n"
            "  ./heat fixed-stencil ROWS COLS K THREADS [options]\n"
            "  ./heat fixed-residual ROWS COLS K THREADS [options]\n"
            "\n"
            "Options:\n"
            "  --repeat COUNT\n"
            "  --trace FILE\n"
            "  --dump FILE\n"
            "  --no-reference\n");
        return EXIT_FAILURE;
    }

    const char *version = argv[1];

    int is_serial =
        strcmp(version, "serial-conv") == 0;

    int is_critical =
        strcmp(version, "critical-conv") == 0;

    int is_reduction =
        strcmp(version, "reduction-conv") == 0;

    int is_fixed_stencil =
        strcmp(version, "fixed-stencil") == 0;

    int is_fixed_residual =
        strcmp(version, "fixed-residual") == 0;

    int is_fixed =
        is_fixed_stencil || is_fixed_residual;

    if (!is_serial &&
        !is_critical &&
        !is_reduction &&
        !is_fixed_stencil &&
        !is_fixed_residual) {

        fprintf(stderr, "ERROR: unknown version '%s'\n", version);
        return EXIT_FAILURE;
    }

    size_t R = 0;
    size_t C = 0;
    size_t requested = 0;
    size_t repeat = 1;

    double tol = 0.0;
    size_t K_fixed = 0;

    /*
     * argv[4] means:
     *
     * convergence modes:
     *     tolerance
     *
     * fixed-work modes:
     *     fixed timestep count K
     */
    if (!parse_size(argv[2], &R) ||
        !parse_size(argv[3], &C) ||
        !parse_size(argv[5], &requested) ||
        R < 3 ||
        C < 3 ||
        requested < 1 ||
        requested > INT_MAX) {

        fprintf(stderr, "ERROR: invalid arguments\n");
        return EXIT_FAILURE;
    }

    if (is_fixed) {
        if (!parse_size(argv[4], &K_fixed) || K_fixed < 1) {
            fprintf(stderr, "ERROR: invalid fixed timestep count K\n");
            return EXIT_FAILURE;
        }
    } else {
        if (!parse_double_positive(argv[4], &tol)) {
            fprintf(stderr, "ERROR: invalid tolerance\n");
            return EXIT_FAILURE;
        }
    }

    const char *trace_path = NULL;
    const char *dump_path = NULL;
    int no_reference = 0;

    for (int i = 6; i < argc; ++i) {

        if (strcmp(argv[i], "--repeat") == 0 &&
            i + 1 < argc) {

            if (!parse_size(argv[++i], &repeat) || repeat < 1) {
                fprintf(stderr, "ERROR: invalid repeat count\n");
                return EXIT_FAILURE;
            }

        } else if (strcmp(argv[i], "--trace") == 0 &&
                   i + 1 < argc) {

            trace_path = argv[++i];

        } else if (strcmp(argv[i], "--dump") == 0 &&
                   i + 1 < argc) {

            dump_path = argv[++i];

        } else if (strcmp(argv[i], "--no-reference") == 0) {

            no_reference = 1;

        } else {

            fprintf(stderr, "ERROR: invalid option\n");
            return EXIT_FAILURE;
        }
    }

    /*
     * Trace mode only makes sense for the convergence experiment,
     * because the existing trace records residual versus timestep.
     */
    if (trace_path && is_fixed) {
        fprintf(stderr,
                "ERROR: --trace is only supported for convergence modes\n");
        return EXIT_FAILURE;
    }

    if (trace_path && repeat != 1) {
        fprintf(stderr, "ERROR: --trace requires --repeat 1\n");
        return EXIT_FAILURE;
    }

    if (R > SIZE_MAX / C ||
        R * C > SIZE_MAX / sizeof(double)) {

        fprintf(stderr, "ERROR: grid too large\n");
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);

    int N_requested = (int)requested;

    /*
     * serial-conv is forced to one thread.
     *
     * fixed-stencil and fixed-residual are OpenMP experiments,
     * including when N=1.
     */
    int N = is_serial ? 1 : N_requested;

    int N_actual =
        is_serial ? 1 : actual_threads(N);

    if (!is_serial && N_actual != N) {
        fprintf(stderr,
                "ERROR: requested %d threads, got %d\n",
                N, N_actual);
        return EXIT_FAILURE;
    }

    size_t count = R * C;
    size_t bytes = count * sizeof(double);

    double *a = malloc(bytes);
    double *b = malloc(bytes);

    double *trace =
        trace_path
        ? malloc(MAX_CONVERGENCE_STEPS * sizeof(double))
        : NULL;

    if (!a || !b || (trace_path && !trace)) {
        fprintf(stderr, "ERROR: allocation failed\n");

        free(a);
        free(b);
        free(trace);

        return EXIT_FAILURE;
    }

    ConvResult last = {a, 0, 0.0, 0};

    double elapsed_total = 0.0;

    size_t expected_k = 0;
    int expected_converged = -1;
    double expected_residual = 0.0;
    int repeat_consistent = 1;

    for (size_t r = 0; r < repeat; ++r) {

        initialize(a, R, C);
        initialize(b, R, C);

        double start = omp_get_wtime();

        if (is_fixed_stencil) {

            last = solve_fixed_stencil(
                a,
                b,
                R,
                C,
                K_fixed,
                N);

        } else if (is_fixed_residual) {

            last = solve_fixed_residual(
                a,
                b,
                R,
                C,
                K_fixed,
                N);

        } else {

            last = run_solver(
                version,
                a,
                b,
                R,
                C,
                tol,
                N,
                trace);
        }

        elapsed_total += omp_get_wtime() - start;

        /*
         * Validation remains outside the timed interval.
         */
        if (!validate_grid(last.grid, R, C) ||
            !isfinite(last.final_residual)) {

            repeat_consistent = 0;
        }

        if (r == 0) {

            expected_k = last.k_actual;
            expected_converged = last.converged;
            expected_residual = last.final_residual;

        } else if (
            last.k_actual != expected_k ||
            last.converged != expected_converged ||
            last.final_residual != expected_residual) {

            repeat_consistent = 0;
        }
    }

    double elapsed =
        elapsed_total / (double)repeat;

    int ok =
        repeat_consistent &&
        validate_grid(last.grid, R, C) &&
        isfinite(last.final_residual);

    double error = 0.0;

    size_t reference_k = last.k_actual;
    double reference_residual = last.final_residual;
    int reference_converged = last.converged;

    if (!no_reference) {

        double *ref_a = malloc(bytes);
        double *ref_b = malloc(bytes);

        if (!ref_a || !ref_b) {
            fprintf(stderr,
                    "ERROR: reference allocation failed\n");

            free(a);
            free(b);
            free(trace);
            free(ref_a);
            free(ref_b);

            return EXIT_FAILURE;
        }

        initialize(ref_a, R, C);
        initialize(ref_b, R, C);

        if (is_fixed) {

            /*
             * For the optional fixed-work experiment, compare against
             * a fixed-step reference running exactly K_fixed steps.
             *
             * You need a solve_serial_fixed() function for this.
             */
            ConvResult reference =
                solve_serial_fixed(
                    ref_a,
                    ref_b,
                    R,
                    C,
                    K_fixed);

            reference_k = reference.k_actual;
            reference_residual = reference.final_residual;
            reference_converged = reference.converged;

            error =
                max_abs_error(
                    last.grid,
                    reference.grid,
                    count);

            ok =
                ok &&
                validate_grid(reference.grid, R, C) &&
                error <= VALIDATION_TOL &&
                last.k_actual == reference.k_actual;

        } else {

            ConvResult reference =
                solve_serial_convergence(
                    ref_a,
                    ref_b,
                    R,
                    C,
                    tol,
                    NULL);

            reference_k = reference.k_actual;
            reference_residual = reference.final_residual;
            reference_converged = reference.converged;

            error =
                max_abs_error(
                    last.grid,
                    reference.grid,
                    count);

            ok =
                ok &&
                validate_grid(reference.grid, R, C) &&
                error <= VALIDATION_TOL &&
                last.k_actual == reference.k_actual &&
                last.converged == reference.converged &&
                fabs(last.final_residual -
                     reference.final_residual)
                    <= VALIDATION_TOL;
        }

        free(ref_a);
        free(ref_b);
    }

    if (dump_path &&
        !dump_grid_csv(
            dump_path,
            last.grid,
            R,
            C)) {

        fprintf(stderr,
                "ERROR: could not write dump file\n");
        ok = 0;
    }

    if (trace_path &&
        !dump_trace_csv(
            trace_path,
            version,
            R,
            C,
            tol,
            N_actual,
            trace,
            last.k_actual)) {

        fprintf(stderr,
                "ERROR: could not write trace file\n");
        ok = 0;
    }

    double updates =
        (double)(R - 2) *
        (double)(C - 2) *
        (double)last.k_actual;

    double mlups =
        elapsed > 0.0
        ? updates / (1e6 * elapsed)
        : 0.0;

    printf("version=%s\n", version);
    printf("rows=%zu\n", R);
    printf("cols=%zu\n", C);

    if (is_fixed) {
        printf("tol=NA\n");
        printf("K_requested=%zu\n", K_fixed);
    } else {
        printf("tol=%.17g\n", tol);
        printf("K_requested=%u\n",
               MAX_CONVERGENCE_STEPS);
    }

    printf("K_actual=%zu\n", last.k_actual);
    printf("N_requested=%d\n", N_requested);
    printf("N_actual=%d\n", N_actual);

    printf(
        "schedule=%s\n",
        is_serial ? "NA" : "static");

    printf("chunk=NA\n");
    printf("tile=NA\n");
    printf("repeat=%zu\n", repeat);
    printf("time_s=%.12f\n", elapsed);
    printf("MLUPS=%.9f\n", mlups);

    if (is_fixed) {
        if (is_fixed_stencil)
            printf("final_residual=NA\n");
        else
            printf("final_residual=%.17g\n", last.final_residual);

        printf("converged=NA\n");
    } else {
        printf("final_residual=%.17g\n", last.final_residual);
        printf("converged=%d\n", last.converged);
    }

    printf(
        "reference_K_actual=%zu\n",
        reference_k);

    if (is_fixed) {
        printf("reference_final_residual=NA\n");
        printf("reference_converged=NA\n");
    } else {
        printf(
            "reference_final_residual=%.17g\n",
            reference_residual);

        printf(
            "reference_converged=%d\n",
            reference_converged);
    }

    printf(
        "max_error=%.17g\n",
        no_reference ? 0.0 : error);

    printf(
        "checksum=%.17g\n",
        checksum(last.grid, count));

    printf("ok=%d\n", ok);

    printf(
        "mode=%s\n",
        is_fixed
        ? "fixed-work"
        : (trace_path
           ? "diagnostic"
           : "convergence"));

    printf(
        "status=%s\n",
        ok ? "ok" : "failed");

    free(a);
    free(b);
    free(trace);

    return ok
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
