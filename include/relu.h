#include "layer.h"

class Relu:public Layer{
    public:
    Tensor forward(const Tensor& input)override{
        return input.relu();
    }
};