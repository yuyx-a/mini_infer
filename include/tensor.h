#pragma once
#include <iostream>
#include <vector>
#include <stdexcept>

class Tensor{
    public:
        Tensor(const std::vector<int>& shape){
            if(shape.empty())throw std::invalid_argument("shape cannot be empty");
            int total=1;
            for(int i=0;i<shape.size();i++){
                if(shape[i]<=0)throw std::invalid_argument("invalid argument");
                total*=shape[i];
            }
            shape_=shape;
            data_.resize(total);
            strides_=shape;
            strides_[shape.size()-1]=1;
            for(int i=shape.size()-1;i>0;i--){
                strides_[i-1]=strides_[i]*shape[i];
            }
        }

        int numel() const{
            return data_.size();
        }

        const std::vector<int>& shape() const{
            return shape_;
        }
        float& at(int index);
        float& at(const std::vector<int>& indices);
        const float& at(const std::vector<int>& indices)const;
        const float& at(int index) const;
        void fill(float value);
        void reshape(const std::vector<int>& new_shape);
        float* data();
        const float* data() const;
        int ndim() const;
        int size(int dim)const;
        Tensor add(const Tensor& other) const;
        Tensor operator+(const Tensor& other)const;
        Tensor& operator+=(const Tensor& other);

        Tensor mul(const Tensor& other) const;
        Tensor operator*(const Tensor& other) const;
        Tensor& operator*=(const Tensor& other);

        Tensor sub(const Tensor& other) const;
        Tensor operator-(const Tensor& other) const;
        Tensor& operator-=(const Tensor& other);

        Tensor div(const Tensor& other) const;
        Tensor operator/(const Tensor& other) const;
        Tensor& operator/=(const Tensor& other);
        Tensor matmul(const Tensor& other) const;
        Tensor relu() const;
        Tensor& relu_();
        Tensor add_bias(const Tensor& bias) const;
        Tensor softmax() const;
    private:
        std::vector<int>shape_;
        std::vector<float>data_;
        std::vector<int>strides_;
        std::vector<float>weight_;
        std::vector<float>bias_;
        
};