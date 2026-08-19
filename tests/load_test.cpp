#include "load.h"

int main() {
    Tensor input({1,3});
    for(int i=0;i<input.numel();i++){
        input.at(i)=i+1;
    }
    Linear linear=load_linear("models/weights.txt");
    Tensor output=linear.forward(input);
    for(int i=0;i<output.numel();i++){
        std::cout<<output.at(i)<<" ";
    }
}