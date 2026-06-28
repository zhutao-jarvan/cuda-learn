#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

__global__ void vecAdd(float *A, float *B, float *C) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    C[i] = A[i] + B[i];
}

#define N 1024*1024*64

// GPU 实现：分配设备内存、拷贝数据、执行内核、拷回结果
// 返回内核执行时间（毫秒），不含内存拷贝时间
float vecAddGPU(float *A, float *B, float *C, int n) {
    float *d_A, *d_B, *d_C;
    cudaMalloc((void **)&d_A, sizeof(float) * n);
    cudaMalloc((void **)&d_B, sizeof(float) * n);
    cudaMalloc((void **)&d_C, sizeof(float) * n);

    cudaMemcpy(d_A, A, sizeof(float) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, sizeof(float) * n, cudaMemcpyHostToDevice);

    // 使用 CUDA event 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    vecAdd<<<4, n / 4>>>(d_A, d_B, d_C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(C, d_C, sizeof(float) * n, cudaMemcpyDeviceToHost);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return ms;
}

// CPU 实现：逐元素相加
// 返回计算时间（毫秒）
float vecAddCPU(float *A, float *B, float *C, int n) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }

    auto stop = std::chrono::high_resolution_clock::now();
    float ms = std::chrono::duration<float, std::milli>(stop - start).count();
    return ms;
}

void printResult(float *C, int n) {
    printf("Result (all %d elements):\n", n);
    for (int i = 0; i < n; i++) {
        printf("%8.1f ", C[i]);
        if ((i + 1) % 16 == 0) printf("\n");
    }
    if (n % 16 != 0) printf("\n");
}

int main(int argc, char **argv)
{
    // 解析参数：-r cpu 测试 CPU，默认测试 GPU
    const char *run = "gpu";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            run = argv[i + 1];
            i++;
        }
    }

    float *A, *B, *C;
    A = (float *)malloc(sizeof(float) * N);
    B = (float *)malloc(sizeof(float) * N);
    C = (float *)malloc(sizeof(float) * N);

    for (int i = 0; i < N; i++) {
        A[i] = i;
        B[i] = i + 1;
    }

    float elapsed = 0;
    if (strcmp(run, "cpu") == 0) {
        elapsed = vecAddCPU(A, B, C, N);
    } else {
        elapsed = vecAddGPU(A, B, C, N);
    }

    // printResult(C, N);

    printf("Vector addition completed successfully.\n");
    printf("Run mode: %s, elapsed time: %.6f ms\n", run, elapsed);

    free(A);
    free(B);
    free(C);

    return 0;
}
