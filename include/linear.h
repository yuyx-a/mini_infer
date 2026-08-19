#pragma once
#include "tensor.h"
#include "layer.h"

class Linear:public Layer{
    private:
        Tensor weight_;
        Tensor bias_;
    public:
        Linear(const Tensor& weight,const Tensor& bias);
        Tensor forward(const Tensor& input)override;    
};