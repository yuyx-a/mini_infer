#include "softmax.h"
#include "tensor.h"

int main(){
    Softmax s;
    Tensor input({2});
    input.at(0)=1;
    input.at(1)=2;
    Tensor output=s.forward(input);
    for(int i=0;i<input.numel();i++){
        std::cout<<output.at(i)<<" ";
    }
}
