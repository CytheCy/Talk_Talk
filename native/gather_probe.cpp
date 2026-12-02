#include "engine/framework/core/execution_context.h"
#include "ggml-alloc.h"
#include <iostream>
int main(){
    using namespace engine;
    core::ExecutionContext execution({core::BackendType::Vulkan,0,6});
    auto *context=ggml_init({1024*1024,nullptr,true});core::ModuleBuildContext ctx{context,"gather-probe",core::BackendType::Vulkan};
    auto table=core::make_tensor(ctx,GGML_TYPE_F32,core::TensorShape::from_dims({4,8}));
    auto index=core::make_tensor(ctx,GGML_TYPE_I32,core::TensorShape::from_dims({1}));
    auto row=core::wrap_tensor(ggml_get_rows(context,table.tensor,index.tensor),core::TensorShape::from_dims({1,8}));
    ggml_set_input(table.tensor);ggml_set_input(index.tensor);ggml_set_output(row.tensor);
    auto *graph=ggml_new_graph(context);ggml_build_forward_expand(graph,row.tensor);
    auto *buffer=ggml_backend_alloc_ctx_tensors(context,execution.backend());
    std::vector<float> values(32);for(int i=0;i<32;++i)values[i]=float(i);core::write_tensor_f32(table,values);
    bool passed=true;
    for(int i:{0,1,2,3,1,0}){
        core::write_tensor_i32(index,{i});
        if(core::compute_backend_graph(execution.backend(),graph,nullptr,"gather-probe")!=GGML_STATUS_SUCCESS)return 2;
        auto actual=core::read_tensor_f32(row.tensor);std::cout<<i<<":"<<actual[0]<<" expected:"<<8*i<<'\n';passed=passed && actual[0]==8*i;
    }
    ggml_backend_buffer_free(buffer);ggml_free(context);return passed?0:1;
}
