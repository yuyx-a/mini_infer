#include "tensor.h"
#include <iostream>
#include <cassert>

template <typename Exception, typename Func>
void expect_throw(Func operation) {
    bool thrown = false;

    try {
        operation();
    } catch (const Exception&) {
        thrown = true;
    }

    assert(thrown);
}
int main() {
    Tensor tensor({2, 3, 4});
    assert(tensor.numel()==24);
    assert(tensor.ndim()==3);
    assert(tensor.size(0)==2);
    assert(tensor.size(1)==3);
    assert(tensor.size(2)==4);
    std::cout<<"basic tests passed"<<std::endl;
    std::vector<int>expected_shape{2,3,4};
    assert(tensor.shape()==expected_shape);
    std::cout<<"shape test passed"<<std::endl;
    tensor.fill(5);
    assert(tensor.at(0)==5);
    assert(tensor.at(23)==5);
    std::cout<<"fill test passed"<<std::endl;
    tensor.at(5)=20;
    assert(tensor.at(5)==20);
    tensor.at({1,2,3})=99;
    assert(tensor.at(23)==99);
    tensor.data()[0]=88;
    assert(tensor.at(0)==88);
    tensor.reshape({4,6});
    std::vector<int> reshaped_shape{4,6};
    assert(tensor.shape()==reshaped_shape);
    assert(tensor.ndim()==2);
    assert(tensor.numel()==24);
    const Tensor& const_tensor=tensor;
    assert(const_tensor.numel()==24);
    assert(const_tensor.ndim()==2);
    assert(const_tensor.size(0)==4);
    assert(const_tensor.shape()==reshaped_shape);
    assert(const_tensor.at(0)==88);
    assert(const_tensor.data()[0]==88);
    std::cout << "normal tests passed" << std::endl;
    std::cout << "all tensor basic tests passed" << std::endl;
    Tensor a({2,3});
    a.at(0)=-2;
    a.at(1)=0;
    a.at(2)=3;
    a.at(3)=-4;
    a.at(4)=5;
    a.at(5)=6;
    Tensor b=a.relu_();
    Tensor A({2,4});
    Tensor bias({4});
    for(int i=0;i<A.numel();i++){
        A.at(i)=i+1;
    }
    for(int i=0;i<bias.numel();i++){
        bias.at(i)=(i+1)*10;
    }
    Tensor c=A.add_bias(bias);
    for(int i=0;i<c.numel();i++){
       std::cout<<c.at(i)<<" ";
    }
    std::cout<<std::endl;
    Tensor s({2});
    s.at(0)=1;
    s.at(1)=2;
    Tensor result=s.softmax();
    for(int i=0;i<s.numel();i++){
        std::cout<<result.at(i)<<" ";
    }
}   