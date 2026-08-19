#include "relu_layer.h"

int main(){
    Tensor input({1,4});
    input.at(0)=-2;
    input.at(1)=0;
    input.at(2)=3;
    input.at(3)=-4;
    Relu relu;
    Tensor output=relu.forward(input);
    for(int i=0;i<output.numel();i++){
        std::cout<<output.at(i)<<" ";
    }
};