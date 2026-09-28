## Hardware core number:

My personal laptop has totally 8 cores:
![alt text](<htop_view_8corerunning.png>)


## Output:

=== Running Correctness Tests ===

Test 0: 1x1 * 1x1
=== Running Unit Test 0 ===
Matrix A:
  5.00 
Matrix B:
  3.00 

Single Threaded Result of A * B:
 15.00 

Multi Threaded Result of A * B:
 15.00 

Results match: Yes
=== Unit Test 0 Completed ===

Test 1: 2x3 * 3x2
=== Running Unit Test 1 ===
Matrix A:
  1.00   2.00   3.00 
  4.00   5.00   6.00 
Matrix B:
  7.00   8.00 
  9.00  10.00 
 11.00  12.00 

Single Threaded Result of A * B:
 58.00  64.00 
139.00 154.00 

Multi Threaded Result of A * B:
 58.00  64.00 
139.00 154.00 

Results match: Yes
=== Unit Test 1 Completed ===

Test 2: 2x2 * 2x2
=== Running Unit Test 2 ===
Matrix A:
  1.00   2.00 
  3.00   4.00 
Matrix B:
  5.00   6.00 
  7.00   8.00 

Single Threaded Result of A * B:
 19.00  22.00 
 43.00  50.00 

Multi Threaded Result of A * B:
 19.00  22.00 
 43.00  50.00 

Results match: Yes
=== Unit Test 2 Completed ===

Test 3: 4x3 * 3x2
=== Running Unit Test 3 ===
Matrix A:
  1.00   2.00   3.00 
  4.00   5.00   6.00 
  7.00   8.00   9.00 
 10.00  11.00  12.00 
Matrix B:
 13.00  14.00 
 15.00  16.00 
 17.00  18.00 

Single Threaded Result of A * B:
 94.00 100.00 
229.00 244.00 
364.00 388.00 
499.00 532.00 

Multi Threaded Result of A * B:
 94.00 100.00 
229.00 244.00 
364.00 388.00 
499.00 532.00 

Results match: Yes
=== Unit Test 3 Completed ===

=== Running Performance Test 0 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 0.005269 |    1.00 |     1.00
           2 |    0.004 |    1.48 |     0.74
                                Results match: Yes
           4 |    0.001 |    3.88 |     0.97
                                Results match: Yes
          16 |    0.003 |    1.98 |     0.12
                                Results match: Yes
          32 |    0.003 |    1.98 |     0.06
                                Results match: Yes
          64 |    0.004 |    1.21 |     0.02
                                Results match: Yes
         128 |    0.005 |    1.15 |     0.01
                                Results match: Yes
=== Running Performance Test 1 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 0.142432 |    1.00 |     1.00
           2 |    0.063 |    2.26 |     1.13
                                Results match: Yes
           4 |    0.039 |    3.66 |     0.92
                                Results match: Yes
          16 |    0.043 |    3.33 |     0.21
                                Results match: Yes
          32 |    0.049 |    2.88 |     0.09
                                Results match: Yes
          64 |    0.054 |    2.64 |     0.04
                                Results match: Yes
         128 |    0.052 |    2.75 |     0.02
                                Results match: Yes
=== Running Performance Test 2 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 74.885360 |    1.00 |     1.00
           2 |   32.876 |    2.28 |     1.14
                                Results match: Yes
           4 |   16.872 |    4.44 |     1.11
                                Results match: Yes
          16 |   15.227 |    4.92 |     0.31
                                Results match: Yes
          32 |   15.317 |    4.89 |     0.15
                                Results match: Yes
          64 |   15.113 |    4.96 |     0.08
                                Results match: Yes
         128 |   15.162 |    4.94 |     0.04
                                Results match: Yes

### result after split into tiles:
=== Running Correctness Tests ===

Test 0: 1x1 * 1x1
=== Running Unit Test 0 ===
Matrix A:
  5.00 
Matrix B:
  3.00 

Single Threaded Result of A * B:
 15.00 

Multi Threaded Result of A * B:
 15.00 

Results match: Yes
=== Unit Test 0 Completed ===

Test 1: 2x3 * 3x2
=== Running Unit Test 1 ===
Matrix A:
  1.00   2.00   3.00 
  4.00   5.00   6.00 
Matrix B:
  7.00   8.00 
  9.00  10.00 
 11.00  12.00 

Single Threaded Result of A * B:
 58.00  64.00 
139.00 154.00 

Multi Threaded Result of A * B:
 58.00  64.00 
139.00 154.00 

Results match: Yes
=== Unit Test 1 Completed ===

Test 2: 2x2 * 2x2
=== Running Unit Test 2 ===
Matrix A:
  1.00   2.00 
  3.00   4.00 
Matrix B:
  5.00   6.00 
  7.00   8.00 

Single Threaded Result of A * B:
 19.00  22.00 
 43.00  50.00 

Multi Threaded Result of A * B:
 19.00  22.00 
 43.00  50.00 

Results match: Yes
=== Unit Test 2 Completed ===

Test 3: 4x3 * 3x2
=== Running Unit Test 3 ===
Matrix A:
  1.00   2.00   3.00 
  4.00   5.00   6.00 
  7.00   8.00   9.00 
 10.00  11.00  12.00 
Matrix B:
 13.00  14.00 
 15.00  16.00 
 17.00  18.00 

Single Threaded Result of A * B:
 94.00 100.00 
229.00 244.00 
364.00 388.00 
499.00 532.00 

Multi Threaded Result of A * B:
 94.00 100.00 
229.00 244.00 
364.00 388.00 
499.00 532.00 

Results match: Yes
=== Unit Test 3 Completed ===

=== Running Performance Test 0 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 0.003477 |    1.00 |     1.00
           2 |    0.002 |    2.27 |     1.14
                                Results match: Yes
           4 |    0.001 |    3.89 |     0.97
                                Results match: Yes
           8 |    0.001 |    2.71 |     0.34
                                Results match: Yes
          16 |    0.001 |    2.44 |     0.15
                                Results match: Yes
          32 |    0.002 |    1.71 |     0.05
                                Results match: Yes
          64 |    0.004 |    0.98 |     0.02
                                Results match: Yes
         128 |    0.004 |    0.78 |     0.01
                                Results match: Yes
=== Running Performance Test 1 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 0.035645 |    1.00 |     1.00
           2 |    0.017 |    2.13 |     1.06
                                Results match: Yes
           4 |    0.010 |    3.72 |     0.93
                                Results match: Yes
           8 |    0.009 |    3.80 |     0.47
                                Results match: Yes
          16 |    0.008 |    4.21 |     0.26
                                Results match: Yes
          32 |    0.009 |    3.92 |     0.12
                                Results match: Yes
          64 |    0.011 |    3.21 |     0.05
                                Results match: Yes
         128 |    0.011 |    3.19 |     0.02
                                Results match: Yes
=== Running Performance Test 2 ===

Thread Count | Time (s) | Speedup | Efficiency
-------------|----------|---------|----------
           1 | 23.391389 |    1.00 |     1.00
           2 |   12.054 |    1.94 |     0.97
                                Results match: Yes
           4 |    5.250 |    4.46 |     1.11
                                Results match: Yes
           8 |    8.280 |    2.82 |     0.35
                                Results match: Yes
          16 |    8.585 |    2.72 |     0.17
                                Results match: Yes
          32 |    8.769 |    2.67 |     0.08
                                Results match: Yes
          64 |    8.890 |    2.63 |     0.04
                                Results match: Yes
         128 |    8.782 |    2.66 |     0.02
                                Results match: Yes


Full screen view when running:
![alt text](<full_screen_running.png>)

After running finish:
![alt text](<htop_view_after_run.png>)

