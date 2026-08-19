# mini_infer

## 项目简介
mini_infer 是一个用 C++ 实现的小型神经网络推理框架，目前支持 Tensor、Linear、ReLU、Softmax、Sequential 和简单的模型文件加载，可以完成基本的前向推理。

## 已实现功能
- Tensor
- MatMul
- Linear
- ReLU
- Softmax
- Sequential
- Model Loader

## 项目结构
```text
include/
src/
tests/
models/
CMakeLists.txt
README.md
```

## 编译
```bash
cmake -S . -B build
cmake --build build
```

## 运行
```bash
./build/model_test
```

## 示例输出
0.5 0.5