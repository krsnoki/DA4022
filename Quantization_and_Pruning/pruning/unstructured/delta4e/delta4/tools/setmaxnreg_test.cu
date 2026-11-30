// Check that setmaxnreg is available: nvcc -gencode arch=compute_120a,code=sm_120a -c setmaxnreg_test.cu (fails for sm_120 / sm_120f)
__global__ void __launch_bounds__(640, 1) k(float* y) {
    if (threadIdx.x < 512) { asm volatile("setmaxnreg.dec.sync.aligned.u32 64;"); y[threadIdx.x] = 1.f; }
    else { asm volatile("setmaxnreg.inc.sync.aligned.u32 200;"); y[threadIdx.x] = 2.f; }
}
