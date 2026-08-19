#include "linear.h"
#include <iostream>

int main(){
    Tensor input({1,3});
    Tensor weight1({3,4});
    Tensor weight2({4,2});
    Tensor bias1({4});
    Tensor bias2({2});
    weight1.fill(1);
    bias1.fill(0);
    weight2.fill(1);
    bias2.fill(0);
    for(int i=0;i<input.numel();i++){
        input.at(i)=i+1;
    }
    Linear layer1(weight1,bias1);
    Linear layer2(weight2,bias2);
    Tensor x1=layer1.forward(input);
    Tensor x2=x1.relu();
    Tensor output=layer2.forward(x2);
    for(int i=0;i<output.numel();i++){
        std::cout<<output.at(i)<<" ";
    }

}