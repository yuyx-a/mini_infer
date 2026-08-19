#include "tensor.h"
#include "layer.h"

class Softmax :public Layer{
    public:
    Tensor forward(const Tensor& input)override{
        return input.softmax();
    }
};