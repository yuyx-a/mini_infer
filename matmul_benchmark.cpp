#include <iostream>
#include <thread>
#include <vector>
#include <chrono>
#include <algorithm>
using namespace std;

void matmul_ikj(const vector<int>& A,const vector<int>& B,vector<int>& C,int M,int N,int K){
    for(int i=0;i<M;i++){
        for(int k=0;k<K;k++){
            int a=A[i*K+k];
            for(int j=0;j<N;j++){
                C[i*N+j]+=a*B[k*N+j];
            }
        }
    }
}

void matmul_ijk(const vector<int>& A,const vector<int>& B,vector<int>& C,int M,int N,int K){
    for(int i=0;i<M;i++){
        for(int j=0;j<N;j++){
            for(int k=0;k<K;k++){
                C[i*N+j]+=A[i*K+k]*B[k*N+j];
            }
        }
    }
}

void matmul_tiled_v1(const vector<int>& A,const vector<int>& B,vector<int>& C,int M,int N,int K,int block_size){
    for(int ii=0;ii<M;ii+=block_size){
        int i_end=min(ii+block_size,M);
        for(int kk=0;kk<K;kk+=block_size){
            int k_end=min(kk+block_size,K);
            for(int jj=0;jj<N;jj+=block_size){
                int j_end=min(jj+block_size,N);
                for(int i=ii;i<i_end;i++){
                    for(int k=kk;k<k_end;k++){
                    int a=A[i*K+k];
                    for(int j=jj;j<j_end;j++){
                        C[i*N+j]+=a*B[k*N+j];
                    }
                }
            }
            }
        }
    }
}

void matmul_tiled_v2(const vector<int>& A,const vector<int>& B,vector<int>& C,int M,int N,int K,int block_size){
    for(int ii=0;ii<M;ii+=block_size){
        int i_end=min(ii+block_size,M);
        for(int jj=0;jj<N;jj+=block_size){
            int j_end=min(jj+block_size,N);
            for(int kk=0;kk<K;kk+=block_size){
                int k_end=min(kk+block_size,K);
                for(int i=ii;i<i_end;i++){
                    for(int k=kk;k<k_end;k++){
                    int a=A[i*K+k];
                    for(int j=jj;j<j_end;j++){
                        C[i*N+j]+=a*B[k*N+j];
                    }
                }
            }
            }
        }
    }
}

void matmul_parallel_ikj(const vector<int>& A,const vector<int>& B,vector<int>& C,int M,int N,int K,int num_threads){
    fill(C.begin(),C.end(),0);

};

int main(){
int M=1024,N=1024,K=1024;
int block_size=32;
vector<int>A(M*K,1);
vector<int>B(K*N,1);
vector<int>C1(M*N,0);
vector<int>C2(M*N,0);
vector<int>C3(M*N,0);
vector<int>C4(M*N,0);
vector<int>C5(M*N,0);
int repeat=5;
double total_ikj=0.0,total_ijk=0.0,total_tiled_v1=0.0,total_tiled_v2=0.0;

//matmul_ikj
for(int r=0;r<repeat;r++){
    fill(C1.begin(),C1.end(),0);
auto start1=std::chrono::high_resolution_clock::now();
matmul_ikj(A,B,C1,M,N,K);
auto end1=std::chrono::high_resolution_clock::now();
total_ikj += std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1).count();
}
//ijk
for(int r=0;r<repeat;r++){
    fill(C2.begin(),C2.end(),0);
auto start2=std::chrono::high_resolution_clock::now();
matmul_ijk(A,B,C2,M,N,K);
auto end2=std::chrono::high_resolution_clock::now();
total_ijk += std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2).count();
}

for(int r=0;r<repeat;r++){
    fill(C3.begin(),C3.end(),0);
    auto start3=std::chrono::high_resolution_clock::now();
    matmul_tiled_v1(A,B,C3,M,N,K,block_size);
    auto end3=std::chrono::high_resolution_clock::now();
    total_tiled_v1 +=std::chrono::duration_cast<std::chrono::milliseconds>(end3-start3).count();
}

for(int r=0;r<repeat;r++){
    fill(C4.begin(),C4.end(),0);
    auto start4=std::chrono::high_resolution_clock::now();
    matmul_tiled_v2(A,B,C4,M,N,K,block_size);
    auto end4=std::chrono::high_resolution_clock::now();
    total_tiled_v2 +=std::chrono::duration_cast<std::chrono::milliseconds>(end4-start4).count();
}
bool ijk_correct=(C1==C2);
bool tiled_correct_v1=(C1==C3);
bool tiled_correct_v2=(C1==C4);

double avg_ikj=1.0*total_ikj/repeat;
double avg_ijk=1.0*total_ijk/repeat;
double avg_tiled_v1=1.0*total_tiled_v1/repeat;
double avg_tiled_v2=1.0*total_tiled_v2/repeat;

cout<<boolalpha;
cout << "ikj vs ijk correctness:" << ijk_correct << endl;
cout << "ikj vs tiled_v1 correctness:" << tiled_correct_v1 << endl;
cout << "ikj vs tiled_v2 correctness: " << tiled_correct_v2 << endl;

cout << "repeat:" << repeat << endl;
cout << "avg ikj time:" << avg_ikj << "ms" << endl;
cout << "avg ijk time:" << avg_ijk << "ms" << endl;
cout << "avg tiled_v1 time:" << avg_tiled_v1 << "ms" << endl;
cout << "avg tiled_v2 time:" << avg_tiled_v2 << "ms" << endl;

double speedup,tiled_ratio_v1,tiled_ratio_v2;
speedup=avg_ijk/avg_ikj;
tiled_ratio_v1=avg_ikj/avg_tiled_v1;
tiled_ratio_v2=avg_ikj/avg_tiled_v2;
cout<<"ikj speedup vs ijk:"<<speedup<<"x"<<endl;
cout<<"tiled_v1 speedup vs ikj:"<<tiled_ratio_v1<<"x"<<endl;
cout<<"tiled_v2 speedup vs ikj:"<<tiled_ratio_v2<<"x"<<endl;
return 0;
}