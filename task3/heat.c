#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#include <omp.h>

#define TOLERANCE 1e-10

static inline double update_cell(const double *old, size_t p, size_t C) {
    return 0.25 * (old[p-C] + old[p+C] + old[p-1] + old[p+1]);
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

static double *solve_serial(
    double *old, double *new,
    size_t R, size_t C, size_t K)
{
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

/* Task 2a and Task 2c untiled baseline: repeated regions, static block. */
static double *solve_repeated(
    double *old, double *new,
    size_t R, size_t C, size_t K, int N)
{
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
        swap_buffers(&old, &new);
    }
    return old;
}

static double *solve_persistent(double *old, double *new,
    size_t R, size_t C, size_t K, int N)
{
    #pragma omp parallel default(none) shared(old, new, R, C, K, N) num_threads(N)
    {
        for (size_t k = 0; k < K; ++k) {
            #pragma omp for schedule(static) 
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    new[p] = update_cell(old, p, C);
                }
            }
            
            #pragma omp single
            swap_buffers(&old, &new);
        }
    }
    return old;
}

static double *solve_nowait(double *old, double *new,
    size_t R, size_t C, size_t K, int N)
{
    #pragma omp parallel default(none) shared(old, new, R, C, K, N) num_threads(N)
    {
        for (size_t k = 0; k < K; ++k) {
            #pragma omp for schedule(static) nowait
            for (size_t i = 1; i < R - 1; ++i) {
                for (size_t j = 1; j < C - 1; ++j) {
                    size_t p = i * C + j;
                    new[p] = update_cell(old, p, C);
                }
            }
            #pragma omp barrier
            #pragma omp single
            swap_buffers(&old, &new);
        }
    }
    return old;
}

static int validate_grid(const double *grid, size_t R, size_t C)
{
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            double value = grid[i * C + j];

            if (!isfinite(value))
                return 0;

            if (value < -TOLERANCE || value > 100.0 + TOLERANCE)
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

    if (*s < '0' || *s > '9')
        return 0;

    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);

    if (errno || *end != '\0' || v > SIZE_MAX)
        return 0;

    *value = (size_t)v;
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

int main(int argc, char **argv)
{
    if (argc < 6 || argc > 9) {
        fprintf(stderr, "Usage: heat serial|repeated|persistent|nowait R C K N [--profile] [--repeat COUNT]\n");
        return EXIT_FAILURE;
    }
    const char *version = argv[1];
    int is_serial = strcmp(version, "serial") == 0;
    int is_row = strcmp(version, "repeated") == 0;
    int is_persistent = strcmp(version, "persistent") == 0;
    int is_nowait = strcmp(version, "nowait") == 0;
    if (!is_serial && !is_row && !is_persistent && !is_nowait) return EXIT_FAILURE;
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

    size_t repeat = 1;
    int profile = 0;
    for (int i = 6; i < argc; ++i) {
        if (!strcmp(argv[i], "--profile")) profile = 1;
        else if (!strcmp(argv[i], "--repeat") && i+1 < argc) {
            if (!parse_size(argv[++i], &repeat) || !repeat) return EXIT_FAILURE;
        } else return EXIT_FAILURE;
    }
    if (R > SIZE_MAX / C || R * C > SIZE_MAX / sizeof(double)) {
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
        fprintf(stderr, "ERROR: requested %d threads, got %d\n", N, N_actual);
        free(a);
        free(b);
        return EXIT_FAILURE;
    }

    double *final_grid = a;
    double elapsed = 0.0;
    for (size_t r = 0; r < repeat; ++r) {
        initialize(a, R, C);
        initialize(b, R, C);
        double start = omp_get_wtime();
        if (is_serial) final_grid = solve_serial(a,b,R,C,K);
        else if (is_row) final_grid = solve_repeated(a,b,R,C,K,N);
        else if (is_persistent) final_grid = solve_persistent(a,b,R,C,K,N);
        else final_grid = solve_nowait(a,b,R,C,K,N);
        elapsed += omp_get_wtime() - start;
    }
    elapsed /= (double)repeat;

    int ok = validate_grid(final_grid, R, C);
    double error = 0.0;

    if (!profile) {
        double *ref_a = malloc(bytes);
        double *ref_b = malloc(bytes);

        if (!ref_a || !ref_b) {
            fprintf(stderr, "ERROR: reference allocation failed\n");
            free(a);
            free(b);
            free(ref_a);
            free(ref_b);
            return EXIT_FAILURE;
        }

        initialize(ref_a, R, C);
        initialize(ref_b, R, C);

        double *reference = solve_serial(ref_a, ref_b, R, C, K);
        error = max_abs_error(final_grid, reference, count);

        ok = ok && validate_grid(reference, R, C) && error <= TOLERANCE;

        free(ref_a);
        free(ref_b);
    }

    double updates = (double)(R - 2) * (double)(C - 2) * (double)K;
    double mlups = elapsed > 0.0 ? updates / (1e6 * elapsed) : 0.0;

    printf("version=%s\n", version);
    printf("rows=%zu\n", R);
    printf("cols=%zu\n", C);
    printf("K_requested=%zu\n", K);
    printf("K_actual=%zu\n", K);
    printf("N_requested=%d\n", N);
    printf("N_actual=%d\n", N_actual);

    printf("schedule=%s\n", is_serial ? "NA" : "static");
    printf("chunk=NA\ntile=NA\n");
    printf("repeat=%zu\n", repeat);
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

    if (R <= 5 && C <= 7 && !profile) {
        for (size_t i = 0; i < R; ++i) {
            printf("grid=");
            for (size_t j = 0; j < C; ++j) {
                printf("%s%.17g", j ? "," : "", final_grid[i * C + j]);
            }
            printf("\n");
        }
    }

    free(a);
    free(b);

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
