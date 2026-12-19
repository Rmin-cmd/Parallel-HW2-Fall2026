#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <omp.h>


static inline size_t index_of(size_t i,
                              size_t j,
                              size_t cols)
{
    return i * cols + j;
}

static inline double update_cell(const double *old,
                                 size_t p,
                                 size_t C)
{
    return 0.25 *
           (old[p-C] +
            old[p+C] +
            old[p-1] +
            old[p+1]);
}


/*
 * Homework initialization:
 *
 * interior = 0
 * top edge except corners = 100
 * all other boundaries = 0
 *
 * Both buffers receive the same initial values.
 */
static void initialize_grids(double *old,
                             double *new_grid,
                             size_t rows,
                             size_t cols)
{
    size_t total = rows * cols;

    /*
     * First make every cell zero.
     */
    for (size_t p = 0; p < total; ++p) {
        old[p] = 0.0;
        new_grid[p] = 0.0;
    }

    /*
     * Top boundary excluding corners.
     */
    for (size_t j = 1; j < cols - 1; ++j) {
        old[index_of(0, j, cols)] = 100.0;
        new_grid[index_of(0, j, cols)] = 100.0;
    }
}


/*
 * Task 1a sequential reference.
 */
static void solve_serial(double **old_ptr,
                         double **new_ptr,
                         size_t rows,
                         size_t cols,
                         int K)
{
    double *old = *old_ptr;
    double *new_grid = *new_ptr;

    /*
     * Timestep loop is sequential.
     */
    for (int step = 0; step < K; ++step) {

        /*
         * Row-major spatial loops.
         *
         * Only interior cells are updated.
         * Boundaries remain untouched.
         */
        for (size_t i = 1; i < rows - 1; ++i) {

            for (size_t j = 1; j < cols - 1; ++j) {

                size_t p = i * cols + j;

                new_grid[p] =
                    update_cell(old, p, cols);
            }
        }

        /*
         * Entire timestep is finished.
         * Swap the pointers.
         */
        double *tmp = old;
        old = new_grid;
        new_grid = tmp;
    }

    *old_ptr = old;
    *new_ptr = new_grid;
}
/*
 * Task 1b: basic OpenMP solver.
 *
 * Required structure:
 * - sequential timestep loop
 * - parallelize outer ROW loop
 * - schedule(static)
 * - no explicit chunk size
 * - swap only after parallel loop finishes
 */
static void solve_omp_basic(double **old_ptr,
                            double **new_ptr,
                            size_t rows,
                            size_t cols,
                            int K)
{
    double *old = *old_ptr;
    double *new_grid = *new_ptr;

    /*
     * IMPORTANT:
     * timestep loop remains sequential.
     */
    for (int step = 0; step < K; ++step) {

        /*
         * OpenMP distributes interior rows among threads.
         *
         * old      : shared, read-only during this timestep
         * new_grid : shared array, but each loop iteration
         *            writes distinct cells
         * rows/cols: shared, read-only
         * i        : private automatically because it is the
         *            OpenMP loop variable
         * j        : private because it is declared inside
         *            each loop iteration
         *
         * There is an implicit barrier at the end.
         */
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < rows - 1; ++i) {

            for (size_t j = 1; j < cols - 1; ++j) {

                size_t p = i * cols + j;

                new_grid[p] =
                    update_cell(old, p, cols);
            }
        }

        /*
         * All threads have finished the timestep here.
         * The parallel region has ended.
         *
         * Therefore this serial pointer swap is safe.
         */
        double *tmp = old;
        old = new_grid;
        new_grid = tmp;
    }

    /*
     * As in the serial solver, old points to the
     * final grid after the final swap.
     */
    *old_ptr = old;
    *new_ptr = new_grid;
}

static int check_finite_range(const double *grid,
                              size_t rows,
                              size_t cols)
{
    const double tol = 1e-10;

    for (size_t i = 0; i < rows; ++i) {

        for (size_t j = 0; j < cols; ++j) {

            double value =
                grid[index_of(i, j, cols)];

            if (!isfinite(value)) {

                fprintf(stderr,
                        "FAIL: non-finite value at (%zu,%zu)\n",
                        i, j);

                return 0;
            }

            if (value < -tol ||
                value > 100.0 + tol) {

                fprintf(stderr,
                        "FAIL: value %.17g outside [0,100] "
                        "at (%zu,%zu)\n",
                        value, i, j);

                return 0;
            }
        }
    }

    return 1;
}


static int check_boundaries(const double *grid,
                            size_t rows,
                            size_t cols)
{
    const double tol = 1e-10;

    /*
     * Top row.
     */
    for (size_t j = 0; j < cols; ++j) {

        double expected =
            (j > 0 && j < cols - 1)
            ? 100.0
            : 0.0;

        if (fabs(grid[index_of(0, j, cols)]
                 - expected) > tol) {

            return 0;
        }
    }

    /*
     * Bottom row.
     */
    for (size_t j = 0; j < cols; ++j) {

        if (fabs(grid[index_of(rows - 1,
                               j,
                               cols)])
            > tol) {

            return 0;
        }
    }

    /*
     * Left/right edges.
     */
    for (size_t i = 0; i < rows; ++i) {

        if (fabs(grid[index_of(i, 0, cols)])
            > tol) {

            return 0;
        }

        if (fabs(grid[index_of(i,
                               cols - 1,
                               cols)])
            > tol) {

            return 0;
        }
    }

    return 1;
}
static int get_actual_team_size(void)
{
    int actual = 1;

    #pragma omp parallel
    {
        #pragma omp single
        {
            actual = omp_get_num_threads();
        }
    }

    return actual;
}

static double checksum(const double *grid,
                       size_t rows,
                       size_t cols)
{
    double sum = 0.0;

    for (size_t i = 0; i < rows; ++i) {

        for (size_t j = 0; j < cols; ++j) {

            sum += grid[index_of(i,
                                 j,
                                 cols)];
        }
    }

    return sum;
}


static void save_grid_csv(const char *filename,
                          const double *grid,
                          size_t rows,
                          size_t cols)
{
    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        perror("fopen");
        exit(EXIT_FAILURE);
    }

    for (size_t i = 0; i < rows; ++i) {

        for (size_t j = 0; j < cols; ++j) {

            fprintf(file,
                    "%.12f",
                    grid[index_of(i,
                                  j,
                                  cols)]);

            if (j + 1 < cols) {
                fprintf(file, ",");
            }
        }

        fprintf(file, "\n");
    }

    fclose(file);
}


static void print_grid(const double *grid,
                       size_t rows,
                       size_t cols)
{
    for (size_t i = 0; i < rows; ++i) {

        for (size_t j = 0; j < cols; ++j) {

            printf("%8.2f ",
                   grid[index_of(i,
                                 j,
                                 cols)]);
        }

        printf("\n");
    }
}


static void usage(const char *program)
{
    fprintf(stderr,
        "Usage:\n"
        "  %s ROWS COLS K [output.csv] [--print]\n\n"
        "Examples:\n"
        "  %s 3 3 1 --print\n"
        "  %s 5 5 2 --print\n"
        "  %s 256 256 100 results/heat_256_k100.csv\n",
        program,
        program,
        program,
        program);
}
static double max_abs_error(const double *a,
                            const double *b,
                            size_t rows,
                            size_t cols)
{
    double max_error = 0.0;

    size_t total = rows * cols;

    for (size_t p = 0; p < total; ++p) {

        double err = fabs(a[p] - b[p]);

        if (err > max_error) {
            max_error = err;
        }
    }

    return max_error;
}

int main(int argc, char **argv)
{
    /*
     * New syntax:
     *
     * ./heat serial ROWS COLS K
     * ./heat omp-basic ROWS COLS K
     * ./heat validate-basic ROWS COLS K
     */
    if (argc < 5 || argc > 7) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    const char *version = argv[1];

    long rows_input = strtol(argv[2], NULL, 10);
    long cols_input = strtol(argv[3], NULL, 10);
    long K_input    = strtol(argv[4], NULL, 10);

    if (rows_input < 3 ||
        cols_input < 3 ||
        K_input < 0) {

        fprintf(stderr,
                "ERROR: rows and cols must be >= 3, "
                "and K must be >= 0.\n");

        return EXIT_FAILURE;
    }

    size_t rows = (size_t)rows_input;
    size_t cols = (size_t)cols_input;
    int K = (int)K_input;

    const char *output_file = NULL;
    int print_requested = 0;

    /*
     * Optional arguments begin at argv[5].
     */
    for (int a = 5; a < argc; ++a) {

        if (strcmp(argv[a], "--print") == 0) {
            print_requested = 1;
        } else {
            output_file = argv[a];
        }
    }

    size_t total = rows * cols;

    /*
     * --------------------------------------------------------
     * VALIDATION MODE
     * --------------------------------------------------------
     *
     * Run serial and OpenMP from identical initial grids,
     * then compare the ENTIRE final arrays.
     */
    if (strcmp(version, "validate-basic") == 0) {

        double *serial_old =
            malloc(total * sizeof(double));

        double *serial_new =
            malloc(total * sizeof(double));

        double *omp_old =
            malloc(total * sizeof(double));

        double *omp_new =
            malloc(total * sizeof(double));

        if (serial_old == NULL ||
            serial_new == NULL ||
            omp_old == NULL ||
            omp_new == NULL) {

            fprintf(stderr,
                    "ERROR: memory allocation failed.\n");

            free(serial_old);
            free(serial_new);
            free(omp_old);
            free(omp_new);

            return EXIT_FAILURE;
        }

        /*
         * Both simulations begin from exactly the same
         * assignment-defined initial state.
         */
        initialize_grids(serial_old,
                         serial_new,
                         rows,
                         cols);

        initialize_grids(omp_old,
                         omp_new,
                         rows,
                         cols);

        /*
         * Correctness mode is NOT a benchmark.
         */
        solve_serial(&serial_old,
                     &serial_new,
                     rows,
                     cols,
                     K);

        solve_omp_basic(&omp_old,
                        &omp_new,
                        rows,
                        cols,
                        K);

        double max_error =
            max_abs_error(serial_old,
                          omp_old,
                          rows,
                          cols);

        int finite_ok =
            check_finite_range(omp_old,
                               rows,
                               cols);

        int boundaries_ok =
            check_boundaries(omp_old,
                             rows,
                             cols);

        int actual_threads =
            get_actual_team_size();

        int error_ok =
            max_error <= 1e-10;

        int ok =
            finite_ok &&
            boundaries_ok &&
            error_ok;

        printf("version=validate-basic\n");
        printf("rows=%zu\n", rows);
        printf("cols=%zu\n", cols);
        printf("K_requested=%d\n", K);
        printf("K_actual=%d\n", K);
        printf("N_actual=%d\n", actual_threads);
        printf("max_error=%.17g\n", max_error);
        printf("finite_range=%s\n",
               finite_ok ? "PASS" : "FAIL");
        printf("boundaries=%s\n",
               boundaries_ok ? "PASS" : "FAIL");
        printf("full_grid_compare=%s\n",
               error_ok ? "PASS" : "FAIL");
        printf("ok=%d\n", ok);

        free(serial_old);
        free(serial_new);
        free(omp_old);
        free(omp_new);

        return ok
            ? EXIT_SUCCESS
            : EXIT_FAILURE;
    }


    /*
     * --------------------------------------------------------
     * NORMAL SERIAL / OPENMP RUN
     * --------------------------------------------------------
     */

    if (strcmp(version, "serial") != 0 &&
        strcmp(version, "omp-basic") != 0) {

        fprintf(stderr,
                "ERROR: unknown version '%s'\n",
                version);

        usage(argv[0]);

        return EXIT_FAILURE;
    }

    double *old =
        malloc(total * sizeof(double));

    double *new_grid =
        malloc(total * sizeof(double));

    if (old == NULL || new_grid == NULL) {

        fprintf(stderr,
                "ERROR: memory allocation failed.\n");

        free(old);
        free(new_grid);

        return EXIT_FAILURE;
    }

    /*
     * Allocation and initialization are OUTSIDE timing.
     */
    initialize_grids(old,
                     new_grid,
                     rows,
                     cols);

    int actual_threads = 1;

    /*
     * Diagnostic team-size check outside simulation timing.
     */
    if (strcmp(version, "omp-basic") == 0) {
        actual_threads =
            get_actual_team_size();
    }

    /*
     * Timer surrounds only the complete simulation.
     */
    double start = omp_get_wtime();

    if (strcmp(version, "serial") == 0) {

        solve_serial(&old,
                     &new_grid,
                     rows,
                     cols,
                     K);

    } else {

        solve_omp_basic(&old,
                        &new_grid,
                        rows,
                        cols,
                        K);
    }

    double elapsed =
        omp_get_wtime() - start;

    /*
     * Correctness diagnostics happen AFTER timing.
     */
    int finite_ok =
        check_finite_range(old,
                           rows,
                           cols);

    int boundaries_ok =
        check_boundaries(old,
                         rows,
                         cols);

    double final_checksum =
        checksum(old,
                 rows,
                 cols);

    printf("version=%s\n", version);
    printf("rows=%zu\n", rows);
    printf("cols=%zu\n", cols);
    printf("K_requested=%d\n", K);
    printf("K_actual=%d\n", K);

    if (strcmp(version, "omp-basic") == 0) {
        printf("N_actual=%d\n",
               actual_threads);
        printf("schedule=static\n");
        printf("chunk=default\n");
    } else {
        printf("N_actual=1\n");
        printf("schedule=NA\n");
        printf("chunk=NA\n");
    }

    printf("time_s=%.9f\n",
           elapsed);

    printf("finite_range=%s\n",
           finite_ok ? "PASS" : "FAIL");

    printf("boundaries=%s\n",
           boundaries_ok ? "PASS" : "FAIL");

    printf("checksum=%.17g\n",
           final_checksum);

    if (print_requested) {

        printf("\nFinal grid:\n");

        print_grid(old,
                   rows,
                   cols);
    }

    /*
     * File output stays outside timing.
     */
    if (output_file != NULL) {

        save_grid_csv(output_file,
                      old,
                      rows,
                      cols);

        printf("output=%s\n",
               output_file);
    }

    free(old);
    free(new_grid);

    return (finite_ok && boundaries_ok)
           ? EXIT_SUCCESS
           : EXIT_FAILURE;
}