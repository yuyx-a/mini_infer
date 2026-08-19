#include "linear.h"

Linear::Linear(const Tensor& weight, const Tensor& bias)
    : weight_(weight), bias_(bias) {
}

Tensor Linear::forward(const Tensor& input){
    Tensor t=input.matmul(weight_);
    return t.add_bias(bias_);
}