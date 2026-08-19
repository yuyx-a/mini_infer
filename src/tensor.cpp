#include "tensor.h"
#include <stdexcept>
#include <cmath>

float& Tensor::at(int index){
    return data_.at(index);
}

const float& Tensor::at(int index) const{
    return data_.at(index);
}

void Tensor::fill(float value){
    for(auto& x:data_){
        x=value;
    }
}

int Tensor::ndim() const{
    return static_cast<int>(shape_.size());
}
float& Tensor::at(const std::vector<int>& indices){
    if(indices.size()!=shape_.size()){
        throw std::invalid_argument("indices dimension mismatch");
    }
    for(int i=0;i<indices.size();i++){
        if(indices[i]<0||indices[i]>=shape_[i]){
            throw std::out_of_range("index out of range");
        }
    }
    int offset=0;
    for(int i=static_cast<int>(indices.size())-1;i>=0;i--){
        offset+=indices[i]*strides_[i];
    }
    return data_.at(offset);
}

const float& Tensor::at(const std::vector<int>& indices)const{
    if(indices.size()!=shape_.size()){
        throw std::invalid_argument("indices dimension mismatch");
    }
    for(int i=0;i<indices.size();i++){
        if(indices[i]<0||indices[i]>=shape_[i]){
            throw std::out_of_range("index out of range");
        }
    }
    int offset=0;
    for(int i=static_cast<int>(indices.size())-1;i>=0;i--){
        offset+=indices[i]*strides_[i];
    }
    return data_.at(offset);
}

void Tensor::reshape(const std::vector<int>& new_shape){
    if(new_shape.empty())throw std::invalid_argument("shape cannot be empty");
    int tot=1;
    for(int i=0;i<new_shape.size();i++){
        if(new_shape[i]<=0){
            throw std::invalid_argument("invalid argument");
        }
        tot*=new_shape[i];
    }
    if(tot!=numel()){
        throw std::invalid_argument("invalid argument");
    }
    shape_=new_shape;
    strides_.resize(shape_.size());
    strides_[shape_.size()-1]=1;
    for(int i=shape_.size()-1;i>0;i--){
        strides_[i-1]=strides_[i]*shape_[i];
    }
}

float* Tensor::data(){
    return data_.data();
}
const float* Tensor::data() const{
    return data_.data();
}
int Tensor::size(int dim)const{
    return shape_.at(dim);
}

Tensor Tensor::add(const Tensor& other)const{
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    Tensor result=other;
    for(int i=0;i<numel();i++){
        result.data_[i]=data_[i]+other.data_[i];
    }
    return result;
}

Tensor Tensor::operator+(const Tensor& other)const{
    return add(other);
}
Tensor& Tensor::operator+=(const Tensor& other){
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    for(int i=0;i<numel();i++){
        data_[i]+=other.data_[i];
    }
    return *this;
}
Tensor Tensor::mul(const Tensor& other) const{
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    Tensor result=other;
    for(int i=0;i<numel();i++){
        result.data_[i]=data_[i]*other.data_[i];
    }
    return result;
}
Tensor Tensor::operator*(const Tensor& other) const{
    return mul(other);
}
Tensor& Tensor::operator*=(const Tensor& other){
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    for(int i=0;i<numel();i++){
        data_[i]*=other.data_[i];
    }
    return *this;
}

Tensor Tensor::sub(const Tensor& other) const{
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    Tensor result=other;
    for(int i=0;i<numel();i++){
        result.data_[i]=data_[i]-other.data_[i];
    }
    return result;
}
Tensor Tensor::operator-(const Tensor& other) const{
    return sub(other);
}
Tensor& Tensor::operator-=(const Tensor& other){
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    for(int i=0;i<numel();i++){
        data_[i]-=other.data_[i];
    }
    return *this;
}

Tensor Tensor::div(const Tensor& other) const{
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    Tensor result=other;
    for(int i=0;i<numel();i++){
        if(other.data_[i]==0)throw std::invalid_argument("divisor is zero");
    }
    for(int i=0;i<numel();i++){
        result.data_[i]=data_[i]/other.data_[i];
    }
    return result;
}
Tensor Tensor::operator/(const Tensor& other) const{
    return div(other);
}
Tensor& Tensor::operator/=(const Tensor& other){
    if(shape_!=other.shape_)throw std::invalid_argument("Tensor shapes do not match");
    for(int i=0;i<numel();i++){
        if(other.data_[i]==0)throw std::invalid_argument("divisor is zero");
    }
    for(int i=0;i<numel();i++){
        data_[i]/=other.data_[i];
    }
    return *this;
}
Tensor Tensor::matmul(const Tensor& other)const{
    if(ndim()!=2||other.ndim()!=2)throw std::invalid_argument("not match");
    if(size(1)!=other.size(0))throw std::invalid_argument("matrix dimensions do not match");
    int M=size(0),K=size(1),N=other.size(1);
    Tensor result({M,N});
    for(int i=0;i<M;i++){
        for(int k=0;k<K;k++){
            for(int j=0;j<N;j++){
                result.at(i*N+j)+=(at(i*K+k)*other.at(k*N+j));
            }
        }
    }
    return result;
}
Tensor Tensor::relu() const{
    Tensor t=*this;
    for(int i=0;i<numel();i++){
        if(at(i)<0)t.at(i)=0;
    }
    return t;
}
Tensor& Tensor::relu_(){
    for(int i=0;i<numel();i++){
        if(at(i)<0)at(i)=0;
    }
    return *this;
}
Tensor Tensor::add_bias(const Tensor& bias) const{
    if(ndim()!=2||bias.ndim()!=1)throw std::invalid_argument("not match");
    if(size(1)!=bias.size(0))throw std::invalid_argument("bias ");
    Tensor t=*this;
    int N=size(1);
    for(int i=0;i<size(0);i++){
        for(int j=0;j<bias.size(0);j++){
            t.at(i*N+j)=at(i*N+j)+bias.at(j);
        }
    }
    return t;
}

Tensor Tensor::softmax() const{
    int B,N;
    if(ndim()==1){
        B=1,N=size(0);
    }
    else if(ndim()==2){
        B=size(0),N=size(1);
    }
    else throw std::invalid_argument("softmax only supports 1D and 2D tensor");
    Tensor result=*this;
    for(int row=0;row<B;row++){
    float max_value=data_[row * N];
    for(int i=1;i<N;i++){
        if(max_value<data_[row * N + i])max_value=data_[row * N + i];
    }
    float sum=0.0;
    for(int i=0;i<N;i++){
        result.at(row * N + i)=exp(data_[row * N + i]-max_value);
        sum+=result.at(row * N + i);
    }
    for(int i=0;i<N;i++){
        result.at(row * N + i)/=sum;
    }
}
    return result;
}