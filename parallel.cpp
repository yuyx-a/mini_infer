#include <iostream>
#include <thread>
#include <vector>
#include <functional>
#include <chrono>

void matmul_ikj_range(const std::vector<int>& A,const std::vector<int>& B,std::vector<int>& C,int M,int N,int K,int row_begin,int row_end){
    for(int i=row_begin;i<row_end;i++){
        for(int k=0;k<K;k++){
            for(int j=0;j<N;j++){
                C[i*N+j]+=A[i*K+k]*B[k*N+j];
            }
        }
    }
}

void matmul_parallel(const std::vector<int>& A,const std::vector<int>& B,std::vector<int>& C,int M, int N, int K,int num_threads) {
    std::vector<std::thread>threads;
    num_threads=std::max(num_threads,1);
    num_threads=std::min(M,num_threads);
    for(int t=0;t<num_threads;t++){
        int row_begin=t*M/num_threads;
        int row_end=(t+1)*M/num_threads;
        threads.emplace_back(matmul_ikj_range,std::cref(A),std::cref(B),std::ref(C),M,N,K,row_begin,row_end);
    }
    for(auto& th:threads){
        th.join();
    }
}

void matmul_tiled_range(const std::vector<int>& A,const std::vector<int>& B,std::vector<int>& C,int M,int N,int K,int block_size,int row_begin,int row_end){
    for(int ii=row_begin;ii<row_end;ii+=block_size){
        int i_end=std::min(row_end,ii+block_size);
        for(int kk=0;kk<K;kk+=block_size){
            int k_end=std::min(K,kk+block_size);
            for(int jj=0;jj<N;jj+=block_size){
                int j_end=std::min(N,jj+block_size);
                for(int i=ii;i<i_end;i++){
                    for(int k=kk;k<k_end;k++){
                        for(int j=jj;j<j_end;j++){
                             C[i*N+j]+=A[i*K+k]*B[k*N+j];
                        }
                    }
                }
            }
        }
    }
}

void matmul_parallel_tiled(const std::vector<int>& A,const std::vector<int>& B,std::vector<int>& C,int M, int N, int K,int block_size,int num_threads){
    num_threads=std::min(M,num_threads);
    num_threads=std::max(1,num_threads);
    block_size=std::max(block_size,1);
    std::vector<std::thread>threads;
    for(int t=0;t<num_threads;t++){
        int row_begin=t*M/num_threads;
        int row_end=(t+1)*M/num_threads;
        threads.emplace_back(matmul_tiled_range,std::cref(A),std::cref(B),std::ref(C),M,N,K,block_size,row_begin,row_end);
    }
    for(auto& it:threads){
        it.join();
    }
}

int main(){
    int M=510,N=513,K=507;
    std::vector<int>A(M*K);
    std::vector<int>B(K*N);
    for(int i=0;i<M*K;i++){
        A[i]=i%7-3;
    }
    for(int i=0;i<K*N;i++){
        B[i]=i%5-2;
    }
    
    std::vector<int>C_serial(M*N,0);
    std::vector<int>C_parallel(M*N,0);
    std::vector<int>thread_counts={1,2,4,8};
    int block_size=128;
    int repeat=10;
    std::fill(C_serial.begin(),C_serial.end(),0);
    matmul_ikj_range(A,B,C_serial,M,N,K,0,M);
    double ikj_time=0.0;
    for(int i=0;i<repeat;i++){
        std::fill(C_serial.begin(),C_serial.end(),0);
        auto start=std::chrono::steady_clock::now();
        matmul_ikj_range(A,B,C_serial,M,N,K,0,M);
        auto end=std::chrono::steady_clock::now();
        auto duration=std::chrono::duration_cast<std::chrono::microseconds>(end-start);
        ikj_time+=duration.count();
    }
    double avg_ikj=ikj_time/repeat/1000.0;

    double one_thread_time=0.0;
    for(int num_threads:thread_counts){
        double parallel_time=0.0;
        std::fill(C_parallel.begin(),C_parallel.end(),0);
        matmul_parallel(A, B, C_parallel, M, N, K, num_threads);
        for(int i=0;i<repeat;i++){
            std::fill(C_parallel.begin(),C_parallel.end(),0);
            auto start=std::chrono::steady_clock::now();
            matmul_parallel(A, B, C_parallel, M, N, K, num_threads);
            auto end=std::chrono::steady_clock::now();
            auto duration=std::chrono::duration_cast<std::chrono::microseconds>(end-start);
            parallel_time+=duration.count();
        }
        double avg_time=parallel_time/repeat/1000.0;
        if(num_threads==1){
            one_thread_time=avg_time;
        }
        double scaling_speedup=one_thread_time/avg_time;
        double efficiency=scaling_speedup/num_threads*100.0;
    std::cout <<std::boolalpha
     << "parallel correctness: "<< (C_serial == C_parallel)<<"\n"
     <<"当前线程数"<<num_threads<<"\n"
     <<"avg time:"<<avg_time<<"ms"<<"\n"
     <<"scaling_speedup:"<<scaling_speedup<<"\n"
     <<"efficiency:"<<efficiency<<"%"<<"\n"
     <<"speedup_vs_serial:"<<avg_ikj/avg_time
     <<std::endl;
    }

    
    for(int num_threads:thread_counts){
        double block_time=0.0;
        std::fill(C_parallel.begin(),C_parallel.end(),0);
        matmul_parallel_tiled(A, B, C_parallel, M, N, K,block_size,num_threads);
        for(int i=0;i<repeat;i++){
            std::fill(C_parallel.begin(),C_parallel.end(),0);
            auto start=std::chrono::steady_clock::now();
            matmul_parallel_tiled(A, B, C_parallel, M, N, K,block_size,num_threads);
            auto end=std::chrono::steady_clock::now();
            auto duration=std::chrono::duration_cast<std::chrono::microseconds>(end-start);
            block_time+=duration.count();
        }
        double avg_time=block_time/repeat/1000.0;
        if(num_threads==1){
            one_thread_time=avg_time;
        }
        double scaling_speedup=one_thread_time/avg_time;
        double efficiency=scaling_speedup/num_threads*100.0;
    std::cout <<std::boolalpha
    << "\n=== parallel tiled, block_size="
    << block_size << " ===\n";
     << "parallel correctness: "<< (C_serial == C_parallel)<<"\n"
     <<"当前线程数"<<num_threads<<"\n"
     <<"当前block size:"<<block_size<<"\n"
     <<"avg time:"<<avg_time<<"ms"<<"\n"
     <<"scaling_speedup:"<<scaling_speedup<<"\n"
     <<"efficiency:"<<efficiency<<"%"<<"\n"
     <<"speedup_vs_serial:"<<avg_ikj/avg_time
     <<std::endl;
    }
}