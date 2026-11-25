#include <stdint.h> 
#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdbool.h>
#include <cuda_profiler_api.h>
#include <vector>
#include <map>
#include <bits/stdc++.h> 


#define PAGE_SIZE (MB(2))

#define GB(X) ((unsigned long)((X)*1024L*1024L*1024L))
#define MB(X) ((X)*1024L*1024L)
#define KB(X) ((X)*1024L)

#define warpSz 32 //*modified*
#define GPU_L2_CACHE_LINE_SIZE 128


using namespace std;

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
        if (code != cudaSuccess)
        {
                fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
                if (abort) exit(code);
        }
}

// Default number of primary-latency samples per run; override at run time.
#define TimeElements 1000
#define NUM_Elems_CacheBlock 32
static uint32_t* pages_2MB;


__device__ uint get_smid(void) {

     uint ret;

     asm("mov.u32 %0, %smid;" : "=r"(ret) );

     return ret;

}


__global__ void RFM_Timing(volatile uint32_t* BaseAddress,
                           volatile uint32_t* SecondaryAddress,
                           uint32_t* dummyVar,
                           uint32_t* times,
                           int secondary_loads,
                           int time_elements)
{

    if(blockIdx.x == 0)
    {   
        uint32_t start,end;
        uint32_t start1,end1;
        uint32_t temp=0;
        uint32_t dummySumReceiver=0;
        // start1 = clock64();
        //asm volatile("mov.u32 %0, %%clock;" : "=r"(start1));
        #pragma unroll 1
        for(int loopVar=0; loopVar<time_elements;loopVar++)
        {
            /* start = clock64();
            end = start;
            while(end - start < 7500)
            {
                end = clock64();
            }
            *dummyVar += end - start;   */
            //__threadfence();
            
            
            //asm volatile ("membar.gl;");
            asm volatile("mov.u32 %0, %%clock;" : "=r"(start));
            asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(BaseAddress)); 
            dummySumReceiver += temp;
            //asm volatile ("membar.gl;");
            asm volatile("mov.u32 %0, %%clock;" : "=r"(end));
            
            times[loopVar] = (end - start);
            
            asm volatile("discard.global.L2 [%0], 128;" : "+l"(BaseAddress));            
        }
        *dummyVar += dummySumReceiver;
        //end1 = clock64();

        //asm volatile("mov.u32 %0, %%clock;" : "=r"(end1));
        //printf("total time: %d\n",end1-start1);
        //*dummyVar = end1 - start1;
        
    }
    else
    { 
        int temp;
        uint64_t start,end;
        start = clock64();
        end = start;
        while(end - start < 50000 )
        {
            end = clock64();
        }
        // *dummyVar += end - start;  
        //#pragma unroll 1
        for(int k=0; k < secondary_loads; k++)
        {    
            asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(SecondaryAddress));
            
            asm volatile ("discard.global.L2 [%0], 128;" : "+l"(SecondaryAddress));
            
        }
        /* start = clock64();
        end = start;
        while(end - start < 5000 )
        {
            end = clock64();
        }
        *dummyVar += end - start; 
        for(int k=0; k <10; k++)
        {    
            asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(SecondaryAddress)); 
            
            asm volatile ("discard.global.L2 [%0], 128;" : "+l"(SecondaryAddress));
            
        }
        start = clock64();
        end = start;
        while(end - start < 5000 )
        {
            end = clock64();
        }
        *dummyVar += end - start; 
        for(int k=0; k <10; k++)
        {    
            asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(SecondaryAddress)); 
            
            asm volatile ("discard.global.L2 [%0], 128;" : "+l"(SecondaryAddress));
            
        }
        start = clock64();
        end = start;
        while(end - start < 5000 )
        {
            end = clock64();
        }
        *dummyVar += end - start; 
        for(int k=0; k <10; k++)
        {    
            asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(SecondaryAddress)); 
            
            asm volatile ("discard.global.L2 [%0], 128;" : "+l"(SecondaryAddress));
            
        } */
                
    }
}


#ifndef RFM_LEAKAGE_KERNEL_ONLY
int main(int argc, char *argv[])
{
    FILE* fptr;
    char line[100];

    int device = 0; // Assuming you want to query the first device
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device);

    if (err != cudaSuccess) {
        std::cerr << "Error getting device properties: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    int clockRateKHz;
    err = cudaDeviceGetAttribute(&clockRateKHz, cudaDevAttrClockRate, device);
    if (err != cudaSuccess) {
        std::cerr << "Error getting clock rate: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    std::cout << "GPU Clock Frequency: " << clockRateKHz / 1000.0 << " MHz" << std::endl;



    uint32_t* dummy;
    uint32_t* dummy_host;
    uint32_t* times;
    uint32_t* times_host;

    if (argc < 3) {
        printf("Usage: %s <number>\n", argv[0]);
        return 1;
    }

    // Convert the second argument to an integer
    int first = atoi(argv[1]);
    int secondary = atoi(argv[2]);
    int secondary_loads = (argc >= 4) ? atoi(argv[3]) : 1000;
    if (secondary_loads < 1) {
        printf("secondary_loads must be at least 1\n");
        return 1;
    }
    int time_elements = (argc >= 5) ? atoi(argv[4]) : TimeElements;
    if (time_elements < 1) {
        printf("time_elements must be at least 1\n");
        return 1;
    }

    vector <uint32_t*> addresses;
    /* while(1)
    {
        uint32_t* temp;
        cudaError_t err = (cudaMalloc((void **)&temp,PAGE_SIZE));
        
        if(err != cudaSuccess)
        {
            //cudaFree(addresses[addresses.size()-1]);
            //addresses.pop_back();
            break;
        }
        addresses.push_back(temp);
    }

    for(int i=0; i<(addresses.size()-1);i++)
    {
        cudaFree(addresses[i]);
    }
    
    pages_2MB = addresses[addresses.size()-1]; */
    gpuErrchk(cudaMalloc((void **) &pages_2MB,PAGE_SIZE));
    uint32_t* f = &pages_2MB[first*32];
    uint32_t* s = &pages_2MB[secondary*32];

   
    gpuErrchk(cudaMalloc((void **) &dummy,sizeof(uint32_t)));
    gpuErrchk(cudaMalloc((void **) &times,time_elements*sizeof(uint32_t)));
    dummy_host = (uint32_t*) malloc(sizeof(uint32_t));
    times_host = (uint32_t*) malloc(time_elements*sizeof(uint32_t));
    

    
    RFM_Timing<<<2,1>>>(f, s, dummy, times, secondary_loads, time_elements);
    
    
    cudaDeviceSynchronize();
    gpuErrchk(cudaMemcpy(times_host,times,time_elements*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(dummy_host,dummy,sizeof(uint32_t), cudaMemcpyDeviceToHost));
    
    printf("total time: %d\n",*dummy_host);
    fptr = fopen("RFM_Leakage_data.txt","w");
    for(int i=0; i<time_elements;i++)
    {
        sprintf(line,"%d\n",times_host[i]);
        fputs(line, fptr);
    }
    fclose(fptr);
    
    cudaDeviceReset();
    return 0;

    
}
#endif