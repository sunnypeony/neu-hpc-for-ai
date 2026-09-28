#include <time.h>
#include <sys/time.h>
#include <pthread.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/********************* Structures *********************/

/*
 * Matrix structure
 * rows: number of rows
 * cols: number of columns
 * data: 2D array of doubles
 * eg:
 * m_data is a pointer to the matrix data, which is a pointer to an array of pointers (each pointing to a row).
 * m_data[i] is a pointer to the i-th row, which is an array of doubles.
 * m_data[i][j] is the element in the i-th row and j-th column.
 * r0 = |a00 a01 a02|
 * r1 = |a10 a11 a12|
 * r2 = |a20 a21 a22|
 * 
 * matrix->data[0] = r0
 * matrix->data[1] = r1
 * matrix->data[2] = r2
 * 
 * 0x000000 |p_addr_0| |p_addr_1| |p_addr_2|
 * 0x000008 |p_addr_8| |p_addr_9| |p_addr_10|
 * p_addr_0 and p_addr_1 are pointers to a00 and a10 respectively, but the addresses are not necessarily contiguous. 
 * The rows are allocated separately, so they may be scattered in memory.
 */

typedef struct {
    size_t rows;
    size_t cols;
    double **data;
} Matrix;

typedef struct {
    Matrix *A; // Pointer to matrix A
    Matrix *B; // Pointer to matrix B
    Matrix *C; // Pointer to result matrix C
    size_t row_start; //includes row_start
    size_t row_end; //excludes row_ends
    size_t col_start; //includes col_start
    size_t col_end; //excludes col_end

    int thread_id;
} ThreadArg;

/********************* Matrix Functions *********************/
/*
 * Create a new matrix with the specified dimensions
 * rows: number of rows
 * cols: number of columns
 * init_random: whether to initialize with random values
 */

Matrix* create_matrix(size_t rows, size_t cols, __uint8_t init_random);

/*
 * Free the memory allocated for a matrix
 * m: pointer to the matrix to be freed
 */

void free_matrix(Matrix *m);

/*
 * Print the elements of a matrix
 * m: pointer to the matrix to be printed
 */

void print_matrix(Matrix *m);

/*
 * Multiply two matrices A and B, returning the result matrix C
 * A: pointer to the first matrix
 * B: pointer to the second matrix
 * Returns: pointer to the result matrix C
 * Memory for the result matrix is allocated within this function and should be freed by the caller.
 */

Matrix* multiply_single(Matrix *A, Matrix *B) ;

/*
 * Check if two matrices are equal within a given tolerance
 * A: pointer to the first matrix
 * B: pointer to the second matrix
 * tolerance: the maximum allowed difference between elements
 * Returns: 1 if matrices are equal, 0 otherwise
 */
int check_matrices_equal(Matrix *A, Matrix *B, double tolerance);

/********************* Thread Functions *********************/
/*
 * Multiply matrices in a multi-threaded manner
 * arg: pointer to the thread argument structure
 * Returns: NULL
 */

void* matmul(void *arg);
/*
 * Multiply matrices in a multi-threaded manner
 * A: pointer to the first matrix
 * B: pointer to the second matrix
 * num_threads: the number of threads to use
 * Returns: pointer to the result matrix C
 */
Matrix* multiply_multi(Matrix *A, Matrix *B, int num_threads);

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1000000.0;
}

Matrix* create_matrix(size_t rows, size_t cols, __uint8_t init_random) {
    Matrix *m = malloc(sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    m->data = malloc(rows * sizeof(double*));
    for (size_t i = 0; i < rows; i++) {
        m->data[i] = malloc(cols * sizeof(double));
        for (size_t j = 0; j < cols; j++) {
            if (init_random) {
                m->data[i][j] = (double)rand() / RAND_MAX; // Initialize to random value
            } else {
                m->data[i][j] = 0.0; // Initialize to zero
            }
        }
    }
    return m;
}

void free_matrix(Matrix *m) {
    if(m == NULL) return;
    for (int i = 0; i < m->rows; i++) {
        if (m->data[i] != NULL) {
            free(m->data[i]);
            m->data[i] = NULL; // Set row pointer to NULL after freeing
        }
    }
    if (m->data != NULL) {
        free(m->data);
        m->data = NULL; // Set data pointer to NULL after freeing
    }
    if (m != NULL) {
        free(m);
        m = NULL; // Set matrix pointer to NULL after freeing
    }
}

void print_matrix(Matrix *m) {
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            printf("%6.2f ", m->data[i][j]);
        }
        printf("\n");
    }
}

Matrix* multiply_single(Matrix *A, Matrix *B) {
    if (A->cols != B->rows) {
        fprintf(stderr, "Matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }
    
    Matrix *C = create_matrix(A->rows, B->cols, 0);
    if(C == NULL) {
        fprintf(stderr, "Memory allocation failed for result matrix\n");
        exit(EXIT_FAILURE);
    }
    
    for (size_t i = 0; i < A->rows; i++) {
        for (size_t j = 0; j < B->cols; j++) {
            C->data[i][j] = 0.0;
            for (size_t k = 0; k < A->cols; k++) {
                C->data[i][j] += A->data[i][k] * B->data[k][j];
            }
        }
    }
    
    return C;
}

void* matmul(void *arg) {
    ThreadArg *t_arg = (ThreadArg *)arg;
    Matrix *A = t_arg->A;
    Matrix *B = t_arg->B;
    Matrix *C = t_arg->C;
    size_t row_start = t_arg->row_start;
    size_t row_end = t_arg->row_end;
    size_t col_start = t_arg->col_start;
    size_t col_end = t_arg->col_end;

    if (A->cols != B->rows) {
        fprintf(stderr, "Matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }

    // printf("Thread %d: Processing rows %d to %d\n", t_arg->thread_id, row_start, row_end - 1);
    
    for (size_t i = row_start; i < row_end; i++) {
        for (size_t j = col_start; j < col_end; j++) {
            C->data[i][j] = 0.0;
            for (size_t k = 0; k < A->cols; k++) {
                C->data[i][j] += A->data[i][k] * B->data[k][j];
            }
        }
    }
    
    return NULL;

}

Matrix* multiply_multi(Matrix *A, Matrix *B, int num_threads) {
    if (A == NULL || B == NULL) {
        fprintf(stderr, "One or both matrices are NULL\n");
        exit(EXIT_FAILURE);
    }

    if (A->cols != B->rows) {
        fprintf(stderr, "Matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }

    if ((size_t)num_threads > A->rows) {
        num_threads = (int)A->rows;
    }

    pthread_t threads[num_threads];
    ThreadArg t_arg[num_threads];
    Matrix *C = create_matrix(A->rows, B->cols, 0);
    if(C == NULL) {
        fprintf(stderr, "Memory allocation failed for result matrix\n");
        exit(EXIT_FAILURE);
    }
    int err = 0;

    size_t tile_rows = sqrt(num_threads);
    while (tile_rows > 0 && num_threads % tile_rows != 0) {
        tile_rows--;
    }
    size_t tile_cols = num_threads / tile_rows;

    size_t rows_per_tile = A->rows / tile_rows; // Ensure all rows are covered
    size_t col_per_tile = B->cols / tile_cols; // Ensure all columns are covered
    for(int i = 0; i < tile_rows; i++) {
        for(int j = 0; j < tile_cols; j++) {
            int t = i * tile_cols + j;
            if(t >= num_threads) break;
            t_arg[t].A = A;
            t_arg[t].B = B;
            t_arg[t].C = C;
            t_arg[t].row_start = i * rows_per_tile;
            t_arg[t].row_end = (i == tile_rows - 1) ? A->rows : (i + 1) * rows_per_tile;
            t_arg[t].col_start = j * col_per_tile;
            t_arg[t].col_end = (j == tile_cols - 1) ? B->cols : (j + 1) * col_per_tile;
            t_arg[t].thread_id = t;
            err= pthread_create(&threads[t], NULL, matmul, &t_arg[t]);
            if(err != 0) {
                fprintf(stderr, "Thread %d created with error: %d\n", t, err);
                exit(err);
            }
        }
    }

    for(int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    return C;
}


int check_matrices_equal(Matrix *A, Matrix *B, double tolerance) {
    if (A == NULL || B == NULL) {
        fprintf(stderr, "One or both matrices are NULL\n");
        exit(EXIT_FAILURE);
    }
    if (A->rows != B->rows || A->cols != B->cols) {
        printf("Matrices have different dimensions: A is %dx%d, B is %dx%d\n", A->rows, A->cols, B->rows, B->cols);
        return 0; // Matrices have different dimensions
    }
    
    for (size_t i = 0; i < A->rows; i++) {
        for (size_t j = 0; j < A->cols; j++) {
            if (fabs(A->data[i][j] - B->data[i][j]) > tolerance) {
                return 0; // Found a difference greater than the tolerance
            }
        }
    } 
    return 1; // Matrices are equal within the specified tolerance
}


/********************* Test Functions *******************/
void calculate_unit_test(__uint8_t test_id, Matrix *A, Matrix *B) {
    printf("=== Running Unit Test %d ===\n", test_id);
    
    printf("Matrix A:\n");
    print_matrix(A);
    
    printf("Matrix B:\n");
    print_matrix(B);

    Matrix *C_single = multiply_single(A, B);
    Matrix *C_multi = multiply_multi(A, B, 4); // Using 4 threads for multi-threaded multiplication
    
    printf("\nSingle Threaded Result of A * B:\n");
    print_matrix(C_single);

    printf("\nMulti Threaded Result of A * B:\n");
    print_matrix(C_multi);

    printf("\nResults match: %s\n", check_matrices_equal(C_single, C_multi, 1e-10) ? "Yes" : "No");

    free_matrix(A);
    free_matrix(B);
    
    free_matrix(C_single);
    free_matrix(C_multi);
    printf("=== Unit Test %d Completed ===\n\n", test_id);
}

void performance_unit_test(__uint8_t test_id, Matrix *A, Matrix *B) {
    if (A == NULL || B == NULL) {
        fprintf(stderr, "One or both matrices are NULL\n");
        exit(EXIT_FAILURE);
    }
    printf("=== Running Performance Test %d ===\n", test_id);
    Matrix *C_single = NULL, *C_multi = NULL;

    // ---------- single-thread baseline ----------
    double start_time = get_time();
    C_single = multiply_single(A, B);
    double single_time = get_time() - start_time;

    printf("\nThread Count | Time (s) | Speedup | Efficiency\n");
    printf("-------------|----------|---------|----------\n");

    printf("%12d | %8.6f | %7.2f | %8.2f\n",
        1, single_time, 1.0, 1.0);

    // ---------- multi-thread tests ----------
    __uint8_t num_threads[] = {2,4,8,16,32,64,128}; // Number of threads for multi-threaded multiplication
    for(int t = 0; t < sizeof(num_threads)/sizeof(num_threads[0]); t++) {
        int threads = num_threads[t];
        double elapsed_time = 0.0;
        double start_time = get_time();
        C_multi = multiply_multi(A, B, threads);
        elapsed_time = get_time() - start_time;

        double speedup = (threads == 1) ? 1.0 : single_time / elapsed_time;
        double efficiency = speedup / threads;

        printf("%12d | %8.3f | %7.2f | %8.2f\n", threads, elapsed_time, speedup, efficiency);
        printf("\t\t\t\tResults match: %s\n", check_matrices_equal(C_single, C_multi, 1e-10) ? "Yes" : "No");
        
        free_matrix(C_multi);
    }
    free_matrix(C_single);
    free_matrix(A);
    free_matrix(B);

    return;
}


/***************************** Full Test**********************************/
void run_correctness_tests() {
    printf("=== Running Correctness Tests ===\n\n");

    Matrix *A, *B, *C_single, *C_multi;

    //test 0: 1x1 * 1x1
    printf("Test 0: 1x1 * 1x1\n");
    A = create_matrix(1, 1, 0);
    B = create_matrix(1, 1, 0);
    A->data[0][0] = 5;
    B->data[0][0] = 3;
    calculate_unit_test(0, A, B);

    
    // test 1: 2x3 * 3x2
    printf("Test 1: 2x3 * 3x2\n");
    A = create_matrix(2, 3, 0);
    B = create_matrix(3, 2, 0);

    A->data[0][0] = 1; A->data[0][1] = 2; A->data[0][2] = 3;
    A->data[1][0] = 4; A->data[1][1] = 5; A->data[1][2] = 6;

    B->data[0][0] = 7;  B->data[0][1] = 8;
    B->data[1][0] = 9;  B->data[1][1] = 10;
    B->data[2][0] = 11; B->data[2][1] = 12;
    calculate_unit_test(1, A, B);

    // test 2: 2x2 * 2x2
    printf("Test 2: 2x2 * 2x2\n");
    A = create_matrix(2, 2, 0);
    B = create_matrix(2, 2, 0);
    A->data[0][0] = 1; A->data[0][1] = 2;
    A->data[1][0] = 3; A->data[1][1] = 4;
    B->data[0][0] = 5; B->data[0][1] = 6;
    B->data[1][0] = 7; B->data[1][1] = 8;
    calculate_unit_test(2, A, B);

    // test 3: 4x3 * 3x2
    printf("Test 3: 4x3 * 3x2\n");
    A = create_matrix(4, 3, 0);
    B = create_matrix(3, 2, 0);
    A->data[0][0] = 1; A->data[0][1] = 2; A->data[0][2] = 3;
    A->data[1][0] = 4; A->data[1][1] = 5; A->data[1][2] = 6;
    A->data[2][0] = 7; A->data[2][1] = 8; A->data[2][2] = 9;
    A->data[3][0] = 10; A->data[3][1] = 11; A->data[3][2] = 12;
    B->data[0][0] = 13; B->data[0][1] = 14;
    B->data[1][0] = 15; B->data[1][1] = 16;
    B->data[2][0] = 17; B->data[2][1] = 18;
    calculate_unit_test(3, A, B);

    return;
}


void run_performance_tests() {
    Matrix *A, *B;
    A = create_matrix(100, 100, 1);
    B = create_matrix(100, 100, 1);
    performance_unit_test(0, A, B);//A,B,C are freed inside performance_unit_test

    A = create_matrix(500, 100, 1);
    B = create_matrix(100, 500, 1);
    performance_unit_test(1, A, B);

    A = create_matrix(1000, 1000, 1);
    B = create_matrix(1000, 5000, 1);
    performance_unit_test(2, A, B);

}

int main() {
    srand(time(NULL));

    run_correctness_tests();
    run_performance_tests();

    return 0;

}




