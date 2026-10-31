// Native single-slot Glimmer backend for p100e-server.
#include "engine.h"
#include "chat.h"
#include "llama.h"
#include "ggml-backend.h"
#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <mutex>
#include <atomic>
#include <iostream>
#include <chrono>
using namespace std;
using J = nlohmann::ordered_json;
constexpr int ctx = 262144;
static string aliasName="glimmer-q8", path, key;
static const llama_vocab *voc;
static common_chat_templates_ptr templates;
static unique_ptr<Glimmer> engine;
static mutex slot;
static atomic<unsigned long> seq{0};

static vector<int> tokens(const string &s) {
    vector<int> ids(s.size()+32);
    int n=llama_tokenize(voc,s.data(),s.size(),ids.data(),ids.size(),true,true);
    if(n<=0) throw invalid_argument("tokenization failed");
    ids.resize(n);
    if(ids.front()!=200000) ids.insert(ids.begin(),200000);
    return ids;
}
struct Request {
    vector<int> ids;
    unique_ptr<common_chat_session> session;
    int limit;
    bool cache;
    string id="chatcmpl-"+to_string(time(nullptr))+"-"+to_string(++seq);
    explicit Request(const J &b) {
        common_chat_templates_inputs in;
        if (!b.at("messages").is_array() || b.at("messages").empty()) throw invalid_argument("messages");
        in.messages=common_chat_msgs_parse_oaicompat(common_json::parse(b.at("messages").dump()));
        for (auto &m:in.messages) if(m.contains_media()) throw invalid_argument("text only");
        if (b.contains("tools") && !b["tools"].is_null() && b.value("tool_choice",J("auto"))!="none")
            in.tools=common_chat_tools_parse_oaicompat(common_json::parse(b["tools"].dump()));
        if (!in.tools.empty() && b.contains("tool_choice") && !b["tool_choice"].is_null())
            in.tool_choice=common_chat_tool_choice_parse_oaicompat(common_json::parse(b["tool_choice"].dump()),in.tools);
        in.parallel_tool_calls=b.value("parallel_tool_calls",true);
        in.reasoning_format=COMMON_REASONING_FORMAT_DEEPSEEK;
        auto effort=b.value("reasoning_effort",string("low"));
        if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].is_object())
            effort=b["chat_template_kwargs"].value("reasoning_effort",effort);
        if (effort!="medium" && effort!="high" && effort!="xhigh") effort="low";
        in.chat_template_kwargs["reasoning_effort"]=J(effort).dump();
        if(b.contains("response_format") && b["response_format"].value("type","")=="json_schema")
            in.json_schema=b["response_format"].at("json_schema").at("schema").dump();
        session=make_unique<common_chat_session>(templates.get(),voc,in);
        ids=tokens(session->prompt().str());
        if(ids.size()>ctx) throw invalid_argument("context");
        limit=b.value("max_completion_tokens",b.value("max_tokens",4096));
        if (limit<1) limit=4096;
        limit=min(limit,ctx+1-int(ids.size()));
        cache=b.value("cache_prompt",true);
    }

    J run(httplib::DataSink *sink) {
        bool stream=sink!=nullptr, connected=true;
        J msg={{"role","assistant"}};
        auto packet=[&](const J &delta,J finish=nullptr) {
            J choice={{"index",0},{stream?"delta":"message",delta},{"finish_reason",finish}};
            return J{{"id",id},{"model",aliasName},{"created",time(nullptr)},
                     {"object",stream?"chat.completion.chunk":"chat.completion"},{"choices",J::array({choice})}};
        };
        auto send=[&](const J &j){
            if(stream && connected) {
                auto data="data: "+j.dump(-1,' ',false,J::error_handler_t::replace)+"\n\n";
                connected=sink->write(data.data(),data.size());
            }
        };
        send(packet(msg));
        unique_lock<mutex> lock(slot);
        int count=0;
        size_t content=0,reason=0;
        bool eog=false;
        auto start=chrono::steady_clock::now();
        double prefill=0;
        auto update=[&](const common_chat_msg &m){
            J delta=J::object();
            auto part=[&](const char *k,const string &s,size_t &offset) {
                if (s.size()<=offset) return;
                try { (void) J(s.substr(offset)).dump(); } catch (const J::type_error &) { return; }
                delta[k]=s.substr(offset);
                offset=s.size();
                msg[k]=s;
            };
            part("reasoning_content",m.reasoning_content,reason);
            part("content",m.content,content);
            if(!delta.empty()) send(packet(delta));
        };
        int hit=engine->generate(ids,limit,cache,[&](int tok,int cached) {
            if(!count) prefill=chrono::duration<double>(chrono::steady_clock::now()-start).count();
            ++count;
            eog=llama_vocab_is_eog(voc,tok);
            if (eog) return false;
            char buf[8192];
            int size=llama_token_to_piece(voc,tok,buf,sizeof(buf),0,true);
            if(size<0) throw runtime_error("piece");
            common_chat_input chunk;
            chunk.append(string(buf,size),tok);
            update(session->feed(chunk));
            return connected;
        });
        lock.unlock();
        const auto &m=session->finish();
        update(m);
        string finish=eog?"stop":"length";
        if (eog && !m.tool_calls.empty()) {
            J calls=J::array();
            for (auto &tc:m.tool_calls) {
                if (tc.name.empty() || !J::accept(tc.arguments)) throw runtime_error("invalid tool call");
                calls.push_back({{"id","call_"+id+"_"+to_string(calls.size())},{"type","function"},
                                 {"function",{{"name",tc.name},{"arguments",tc.arguments}}}});
            }
            msg["tool_calls"]=calls;
            for(size_t i=0;i<calls.size();++i) calls[i]["index"]=i;
            send(packet({{"tool_calls",calls}}));
            finish="tool_calls";
        }
        if(!msg.contains("content")) msg["content"]="";
        auto result=packet(stream?J::object():msg,finish);
        result["usage"]={{"prompt_tokens",ids.size()},{"completion_tokens",count},{"total_tokens",ids.size()+count},
                         {"prompt_tokens_details",{{"cached_tokens",hit}}}};
        result["timings"]={{"cache_n",hit},{"prompt_n",ids.size()-hit},{"predicted_n",count},{"prompt_ms",prefill*1000}};
        fprintf(stderr,"prompt=%zu cached=%d prefill=%.3f generated=%d finish=%s\n",ids.size(),hit,prefill,count,finish.c_str());
        send(result);
        if(stream && connected) sink->write("data: [DONE]\n\n",14);
        return result;
    }
};

static void reply(httplib::Response &res,const J &body,int status=200) {
    res.status=status;
    res.set_content(body.dump(),"application/json");
}
int main(int argc,char **argv) try {
    string host="127.0.0.1", keyfile;
    int port=8080;
    bool test=false;
    for(int i=1;i<argc;i++) {
        string arg=argv[i];
        if(arg=="--check") { test=true; continue; }
        if(++i>=argc) throw invalid_argument("missing value");
        if(arg=="-m") path=argv[i];
        else if(arg=="--host") host=argv[i];
        else if(arg=="--port") port=stoi(argv[i]);
        else if(arg=="--alias") aliasName=argv[i];
        else if(arg=="--api-key-file") keyfile=argv[i];
        else throw invalid_argument("unknown option");
    }
    if(!test && (!(ifstream(keyfile)>>key) || key.empty())) throw runtime_error("missing API key");
    if(!ggml_backend_reg_count()) throw runtime_error("backend");
    auto mp=llama_model_default_params();
    mp.vocab_only=true;
    mp.n_gpu_layers=0;
    ggml_backend_dev_t dev[]={nullptr};
    mp.devices=dev;
    auto lm=llama_model_load_from_file(path.c_str(),mp);
    if(!lm) throw runtime_error("model");
    voc=llama_model_get_vocab(lm);
    if(llama_vocab_n_tokens(voc)!=202048) throw runtime_error("vocabulary");
    // Match the baseline renderer, which has no strftime_now global.
    const char *raw=llama_model_chat_template(lm,nullptr);
    if (!raw) throw runtime_error("missing Glimmer template");
    string format(raw);
    string date="strftime_now('%Y-%m-%d') if strftime_now is defined else none";
    auto at=format.find(date);
    if(at!=string::npos) format.replace(at,date.size(),"none");
    templates=common_chat_templates_init(lm,format);
    if(test) {
        string line;
        while(getline(cin,line)) {
            Request r(J::parse(line));
            cout<<r.session->prompt().str()<<endl;
        }
        return 0;
    }
    engine.reset(load_glimmer(path));
    httplib::Server srv;
    srv.set_payload_max_length(16*1024*1024);
    srv.set_pre_routing_handler([](const httplib::Request &req,httplib::Response &res) {
        if(req.path=="/health" || req.path=="/v1/health") {
            reply(res,{{"status","ok"}});
        } else if(req.get_header_value("Authorization")!="Bearer "+key && req.get_header_value("x-api-key")!=key) {
            reply(res,{{"error",{{"message","Unauthorized"}}}},401);
        } else return httplib::Server::HandlerResponse::Unhandled;
        return httplib::Server::HandlerResponse::Handled;
    });
    srv.Get("/props",[](const auto &,auto &res){
        reply(res,{{"model_path",path},{"model_alias",aliasName},{"total_slots",1},
                   {"modalities",{{"vision",false},{"audio",false}}},
                   {"default_generation_settings",{{"n_ctx",ctx}}}});
    });
    srv.Get(R"(/(v1/)?models)",[](const auto &,auto &res){
        J model={{"id",aliasName},{"object","model"},{"owned_by","p100e"},{"created",0},
                 {"context_length",ctx},{"meta",{{"n_ctx_train",ctx}}},{"capabilities",{"completion","tools"}}};
        reply(res,{{"object","list"},{"data",J::array({model})}});
    });
    srv.Post(R"(/(v1/)?(chat/completions|apply-template|tokenize))",[](const httplib::Request &req,httplib::Response &res){
        try {
            auto body=J::parse(req.body);
            if(req.path.find("tokenize")!=string::npos) {
                reply(res,{{"tokens",tokens(body.at("content").get<string>())}});
                return;
            }
            auto r=make_shared<Request>(body);
            if(req.path.find("apply-template")!=string::npos)
                reply(res,{{"prompt",r->session->prompt().str()}});
            else if(body.value("stream",false)) {
                res.set_header("Cache-Control","no-cache");
                res.set_chunked_content_provider("text/event-stream",[r](size_t,httplib::DataSink &sink){
                    try { r->run(&sink); }
                    catch(const exception &){ cerr<<"stream error"<<endl; return false; }
                    sink.done();
                    return true;
                });
            } else reply(res,r->run(nullptr));
        } catch(const exception &e) {
            cerr<<"request error "<<typeid(e).name()<<endl;
            reply(res,{{"error",{{"message","Invalid text request or generation failed"},{"type","invalid_request_error"}}}},400);
        }
    });
    return srv.listen(host,port)?0:1;
} catch(const exception &e) {
    cerr<<e.what()<<endl;
    return 1;
}
