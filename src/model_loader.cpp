#include "model_loader.h"
#include <fstream>
#include <string>
#include <sstream>
#include "sequential.h"
#include "relu.h"
#include "linear.h"
#include "load.h"
#include "softmax.h"
#include <memory>
#include <stdexcept>

Sequential load_model(const std::string& path){
    std::ifstream file(path);
    if(!file.is_open()){
        throw std::runtime_error ("model file open failed");
    }
    std::string line;
    Sequential model;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string type;
        iss>>type;
        std::string weight_path;
        if (type=="Linear") {
            if(!(iss>>weight_path)){
                throw std::runtime_error("missing linear weight path");
            }
            else{
            Linear linear=load_linear(weight_path);
            model.add(std::make_unique<Linear>(linear));
            }
        }
        else if (type=="ReLU") {
            model.add(std::make_unique<Relu>());
        }
        else if(type=="Softmax"){
            model.add(std::make_unique<Softmax>());
        }
        else{
            throw std::runtime_error ("unknown layer type");
        }
    }
    return model;
}