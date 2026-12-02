#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/graph_optimizer.h"
#include "ggml-alloc.h"
#include <iostream>
#include <cmath>
int main(int argc,char**){
    using namespace engine;
    core::ExecutionContext execution({core::BackendType::Vulkan,0,6});
    auto *context=ggml_init({1024*1024,nullptr,true});core::ModuleBuildContext ctx{context,"broadcast-probe",core::BackendType::Vulkan};
    auto frequencies=core::make_tensor(ctx,GGML_TYPE_F32,core::TensorShape::from_dims({128}));
    auto time=core::make_tensor(ctx,GGML_TYPE_F32,core::TensorShape::from_dims({4,1}));
    auto shape=core::make_tensor(ctx,GGML_TYPE_F32,core::TensorShape::from_dims({4,128}));
    auto *repeat=ggml_repeat(context,frequencies.tensor,shape.tensor);
    auto *phase=ggml_mul(context,repeat,ggml_scale(context,time.tensor,1000.0f));
    ggml_set_input(frequencies.tensor);ggml_set_input(time.tensor);ggml_set_output(phase);
    auto *graph=ggml_new_graph(context);ggml_build_forward_expand(graph,phase);
    auto options=runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Gpu);
    if(argc>1) options.fold_two_sided_broadcast_repeats=false;
    runtime::optimize_graph(*graph,options);
    auto *buffer=ggml_backend_alloc_ctx_tensors(context,execution.backend());
    std::vector<float> values(128);for(int i=0;i<128;++i)values[i]=(i+1)*.001f;
    core::write_tensor_f32(frequencies,values);core::write_tensor_f32(time,{0.f,.1f,.3f,.6f});
    if(core::compute_backend_graph(execution.backend(),graph,nullptr,"broadcast-probe")!=GGML_STATUS_SUCCESS)return 2;
    auto actual=core::read_tensor_f32(phase);float times[]={0.f,.1f,.3f,.6f};float max_error=0;
    for(int row=0;row<4;++row){
        for(int col=0;col<128;++col)max_error=std::max(max_error,std::abs(actual[row*128+col]-times[row]*1000*values[col]));
        std::cout<<"row "<<row<<" first="<<actual[row*128]<<" expected="<<times[row]*1000*values[0]<<'\n';
    }
    std::cout<<"max_abs_error="<<max_error<<'\n';ggml_backend_buffer_free(buffer);ggml_free(context);return max_error<.001f?0:1;
}
