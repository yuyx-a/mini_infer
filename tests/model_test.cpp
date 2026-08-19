#include <fstream>
#include <iostream>
#include "model_loader.h"

int main(){
    Tensor input({1,3});
    for(int i=0;i<input.numel();i++){
        input.at(i)=i+1;
    }
    Sequential model = load_model("models/model.txt");
    Tensor output=model.forward(input);
    for (int i = 0; i < output.numel(); i++) {
        std::cout << output.at(i) << " ";
    }
}