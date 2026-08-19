#include "sequential.h"
#include "relu.h"
#include "linear.h"
#include <iostream>

int main(){
    Sequential m;
    Tensor weight1({3,2});
    Tensor bias1({2});
    weight1.fill(1);
    bias1.fill(-7);
    Tensor weight2({2,1});
    Tensor bias2({1});
    weight2.fill(1);
    bias2.fill(0);
    Tensor input({2,3});
    
    for(int i=0;i<input.numel();i++){
        input.at(i)=i+1;
    }
    auto l1=std::make_unique<Linear>(weight1,bias1);
    m.add(std::move(l1));
    auto relu=std::make_unique<Relu>();
    m.add(std::move(relu));
    auto l2=std::make_unique<Linear>(weight2,bias2);
    m.add(std::move(l2));
    Tensor output=m.forward(input);
    for(int i=0;i<output.numel();i++){
        std::cout<<output.at(i)<<" ";
    }
}