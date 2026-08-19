#include "load.h"
#include <fstream>
#include <stdexcept>

Linear load_linear(const std::string& path){
    std::ifstream file(path);
    if(!file.is_open()){
        throw std::runtime_error("open failed");
    }
    int rows,cols;
    file>>rows>>cols;
    Tensor weight({rows,cols});
    for(int i=0;i<weight.numel();i++){
        file>>weight.at(i);
    }
    int bias_size;
    file>>bias_size;
    Tensor bias({bias_size});
    for(int i=0;i<bias.numel();i++){
        file>>bias.at(i);
    }
    return Linear(weight,bias);
}