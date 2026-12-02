#include "engine/community_models/auk/flow.h"
#include "engine/framework/debug/trace.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
using namespace engine;
std::vector<float> read(const std::filesystem::path & p) {
    auto bytes=std::filesystem::file_size(p);
    if (!bytes || bytes%sizeof(float)) throw std::runtime_error("Invalid tensor byte count");
    std::vector<float> v(bytes/sizeof(float));std::ifstream f(p,std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()),bytes)) throw std::runtime_error("Tensor read failed");
    for(auto x:v) if(!std::isfinite(x)) throw std::runtime_error("Nonfinite tensor");
    return v;
}
void write(const std::filesystem::path & p,const std::vector<float>& v){
    std::ofstream f(p,std::ios::binary);
    if(!f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float))) throw std::runtime_error("Tensor write failed");
}
int main(int argc,char**argv){
    try {
        if(argc!=6) throw std::runtime_error("flow_probe MODEL TEXT_F32 REF_F32 NOISE_F32 OUTPUT_DIR");
        auto text=read(argv[2]),ref=read(argv[3]),noise=read(argv[4]);
        if(text.size()%2048||ref.size()%64||noise.size()%64) throw std::runtime_error("Tensor dimension mismatch");
        std::filesystem::path out(argv[5]);std::filesystem::create_directories(out);
        debug::configure_logging({true,(out/"runtime.log").string()});
        core::ExecutionContext execution({core::BackendType::Vulkan,0,6});
        auto source=assets::open_tensor_source(argv[1]);
        models::auk::FlowRuntime flow(execution,*source,noise.size()/64,text.size()/2048,false,false,true,ref.size()/64,ref.size()/64,4);
        auto result=flow.embed(noise,text,0.0f,0.0f,ref);
        write(out/"time.f32",result.time);write(out/"text.f32",result.text);write(out/"audio.f32",result.audio);
        write(out/"first_audio.f32",result.first_block_audio);write(out/"first_text.f32",result.first_block_text);
        write(out/"double_audio.f32",result.double_stream_audio);write(out/"double_text.f32",result.double_stream_text);
        write(out/"single.f32",result.single_stream);write(out/"velocity.f32",result.velocity);
        for(auto &entry:result.first_block_boundaries)write(out/("first-"+entry.first+".f32"),entry.second);
        setenv("AUK_FLOW_CAPTURE_DIR",out.c_str(),1);
        auto sampled=flow.sample(noise,text,4,-1.0f,0.0f,ref,true);
        write(out/"sample.f32",sampled);
        if(std::getenv("AUK_FLOW_PROBE_SAMPLE_ONLY"))return 0;
        const float times[]={0.0f,0.07612049579620361f,0.2928932309150696f,0.6173166036605835f,1.0f};
        auto current=noise;
        for(int step=0;step<4;++step){
            auto velocity=flow.embed(current,text,times[step],0.0f,ref).velocity;
            write(out/("step-"+std::to_string(step)+".f32"),velocity);
            for(size_t i=0;i<current.size();++i)current[i]+=(times[step+1]-times[step])*velocity[i];
        }
        write(out/"manual-sample.f32",current);
        std::cout<<"Trained Vulkan generator probe completed\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
