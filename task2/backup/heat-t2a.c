
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#include <omp.h>

#define TOLERANCE 1e-10

/* Required stencil: do not change. */
static inline double update_cell(
    const double *old, size_t p, size_t C
) {
    return 0.25 * (
        old[p-C] + old[p+C] +
        old[p-1] + old[p+1]
    );
}

/* Initialize one grid. */
static void initialize(double *grid, size_t R, size_t C)
{
    for (size_t p = 0; p < R * C; ++p)
        grid[p] = 0.0;

    for (size_t j = 1; j < C - 1; ++j)
        grid[j] = 100.0;
}

/* Swap the two buffer pointers. */
static inline void swap_buffers(double **old, double **new)
{
    double *tmp = *old;
    *old = *new;
    *new = tmp;
}

/* Plain sequential reference: no OpenMP directives. */
static double *solve_serial(
    double *old, double *new,
    size_t R, size_t C, size_t K
) {
    for (size_t k = 0; k < K; ++k) {

        for (size_t i = 1; i < R - 1; ++i) {
            for (size_t j = 1; j < C - 1; ++j) {

                size_t p = i * C + j;
                new[p] = update_cell(old, p, C);
            }
        }

        swap_buffers(&old, &new);
    }

    return old;
}

/* Task 2a: row-based parallelization. */
static double *solve_row(
    double *old, double *new,
    size_t R, size_t C, size_t K, int N
) {
    for (size_t k = 0; k < K; ++k) {

        #pragma omp parallel for default(none) \
            shared(old, new, R, C, N) \
            num_threads(N) schedule(static)
        for (size_t i = 1; i < R - 1; ++i) {

            for (size_t j = 1; j < C - 1; ++j) {

                size_t p = i * C + j;
                new[p] = update_cell(old, p, C);
            }
        }

        /* All threads have completed the timestep. */
        swap_buffers(&old, &new);
    }

    return old;
}

/* Task 2a: column-based parallelization. */
static double *solve_column(
    double *old, double *new,
    size_t R, size_t C, size_t K, int N
) {
    for (size_t k = 0; k < K; ++k) {

        #pragma omp parallel for default(none) \
            shared(old, new, R, C, N) \
            num_threads(N) schedule(static)
        for (size_t j = 1; j < C - 1; ++j) {

            for (size_t i = 1; i < R - 1; ++i) {

                size_t p = i * C + j;
                new[p] = update_cell(old, p, C);
            }
        }

        /* All threads have completed the timestep. */
        swap_buffers(&old, &new);
    }

    return old;
}

/* Check finite values, valid range and fixed boundaries. */
static int validate_grid(
    const double *grid, size_t R, size_t C
) {
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {

            double value = grid[i * C + j];

            if (!isfinite(value))
                return 0;

            if (value < -TOLERANCE ||
                value > 100.0 + TOLERANCE)
                return 0;

            if (i == 0 || i == R - 1 ||
                j == 0 || j == C - 1) {

                double expected =
                    (i == 0 && j > 0 && j < C - 1)
                    ? 100.0 : 0.0;

                if (value != expected)
                    return 0;
            }
        }
    }

    return 1;
}

/* Compare every cell, including boundaries. */
static double max_abs_error(
    const double *a, const double *b, size_t count
) {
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

/* Diagnostic only: not proof of correctness. */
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

    if (*s < '0' || *s > '9')
        return 0;

    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);

    if (errno || *end != '\0' || v > SIZE_MAX)
        return 0;

    *value = (size_t)v;
    return 1;
}

/* Inspect team size outside the timed simulation. */
static int actual_threads(int N)
{
    int actual = 1;

    #pragma omp parallel num_threads(N) \
        default(none) shared(actual, N)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }

    return actual;
}

int main(int argc, char **argv)
{
    if (argc != 6 && argc != 7) {
        fprintf(stderr,
            "Usage: %s serial|row|column "
            "ROWS COLS K THREADS [--profile]\n",
            argv[0]);
        return EXIT_FAILURE;
    }

    const char *version = argv[1];

    int is_serial = strcmp(version, "serial") == 0;
    int is_row = strcmp(version, "row") == 0;
    int is_column = strcmp(version, "column") == 0;

    if (!is_serial && !is_row && !is_column) {
        fprintf(stderr, "ERROR: invalid version\n");
        return EXIT_FAILURE;
    }

    int profile = argc == 7;

    if (profile && strcmp(argv[6], "--profile") != 0) {
        fprintf(stderr, "ERROR: invalid option\n");
        return EXIT_FAILURE;
    }

    size_t R, C, K, requested;

    if (!parse_size(argv[2], &R) ||
        !parse_size(argv[3], &C) ||
        !parse_size(argv[4], &K) ||
        !parse_size(argv[5], &requested) ||
        R < 3 || C < 3 ||
        requested < 1 || requested > INT_MAX ||
        (is_serial && requested != 1)) {

        fprintf(stderr, "ERROR: invalid arguments\n");
        return EXIT_FAILURE;
    }

    if (R > SIZE_MAX / C ||
        R * C > SIZE_MAX / sizeof(double)) {
        fprintf(stderr, "ERROR: grid too large\n");
        return EXIT_FAILURE;
    }

    int N = (int)requested;

    omp_set_dynamic(0);

    size_t count = R * C;
    size_t bytes = count * sizeof(double);

    double *a = malloc(bytes);
    double *b = malloc(bytes);

    if (!a || !b) {
        fprintf(stderr, "ERROR: allocation failed\n");
        free(a);
        free(b);
        return EXIT_FAILURE;
    }

    initialize(a, R, C);
    initialize(b, R, C);

    int N_actual = is_serial ? 1 : actual_threads(N);

    if (N_actual != N) {
        fprintf(stderr,
            "ERROR: requested %d threads, got %d\n",
            N, N_actual);
        free(a);
        free(b);
        return EXIT_FAILURE;
    }

    double *final_grid;

    /* Start timing: initialization is excluded. */
    double start = omp_get_wtime();

    if (is_serial)
        final_grid = solve_serial(a, b, R, C, K);
    else if (is_row)
        final_grid = solve_row(a, b, R, C, K, N);
    else
        final_grid = solve_column(a, b, R, C, K, N);

    double elapsed = omp_get_wtime() - start;
    /* Stop timing before validation or output. */

    int ok = validate_grid(final_grid, R, C);
    double error = 0.0;

    if (!profile) {

        double *ref_a = malloc(bytes);
        double *ref_b = malloc(bytes);

        if (!ref_a || !ref_b) {
            fprintf(stderr,
                "ERROR: reference allocation failed\n");
            free(a);
            free(b);
            free(ref_a);
            free(ref_b);
            return EXIT_FAILURE;
        }

        initialize(ref_a, R, C);
        initialize(ref_b, R, C);

        double *reference =
            solve_serial(ref_a, ref_b, R, C, K);

        error = max_abs_error(
            final_grid, reference, count
        );

        ok = ok &&
             validate_grid(reference, R, C) &&
             error <= TOLERANCE;

        free(ref_a);
        free(ref_b);
    }

    double updates =
        (double)(R - 2) * (double)(C - 2) * (double)K;

    double mlups =
        elapsed > 0.0 ? updates / (1e6 * elapsed) : 0.0;

    printf("version=%s\n", version);
    printf("rows=%zu\n", R);
    printf("cols=%zu\n", C);
    printf("K_requested=%zu\n", K);
    printf("K_actual=%zu\n", K);
    printf("N_requested=%d\n", N);
    printf("N_actual=%d\n", N_actual);
    printf("schedule=%s\n", is_serial ? "NA" : "static");
    printf("chunk=NA\n");
    printf("tile=NA\n");
    printf("repeat=1\n");
    printf("time_s=%.12f\n", elapsed);
    printf("MLUPS=%.9f\n", mlups);

    if (profile)
        printf("max_error=NA\n");
    else
        printf("max_error=%.17g\n", error);

    printf("checksum=%.17g\n", checksum(final_grid, count));
    printf("ok=%d\n", ok);
    printf("mode=%s\n", profile ? "profile" : "fixed");
    printf("status=%s\n", ok ? "ok" : "failed");

    /* Print small grids for exact-value correctness tests. */
    if (R <= 5 && C <= 7 && !profile) {
        for (size_t i = 0; i < R; ++i) {
            printf("grid=");
            for (size_t j = 0; j < C; ++j) {
                printf("%s%.17g",
                    j ? "," : "",
                    final_grid[i * C + j]);
            }
            printf("\n");
        }
    }

    free(a);
    free(b);

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

