#pragma once
#include "layer.h"
#include <vector>
#include <memory>

class Sequential:public Layer{
    private:
    std::vector<std::unique_ptr<Layer>>layers_;
    
    public:
    void add(std::unique_ptr<Layer>layer){
        layers_.push_back(std::move(layer));
    }
    Tensor forward(const Tensor& input)override;
};