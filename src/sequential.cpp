#include "sequential.h"

Tensor Sequential::forward(const Tensor& input){
    Tensor x=input;
    for(int i=0;i<layers_.size();i++){
        x=layers_[i]->forward(x);
    }
    return x;
};