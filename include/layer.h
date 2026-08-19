#pragma once
#include "tensor.h"

class Layer{
    public:
    virtual Tensor forward(const Tensor& input)=0;

};
