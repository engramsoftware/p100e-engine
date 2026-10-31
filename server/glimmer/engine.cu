#define P100E_GLIMMER_ENGINE
#include "../../tools/glimmer/glimmer.cu"
#include "engine.h"

// Snapshots end at full prefill batches. Always replay the last chunk for logits.
struct Snapshot {
    vector<int> prefix;
    vector<unsigned char> data;
    uint64_t age = 0;
    void transfer(Model &m, bool save) {
        size_t offset = 0;
        for (auto &a : m.r) {
            a.set();
            for (auto &l : a.layers) {
                size_t bytes = sizeof(KV) * min(prefix.size(), size_t(l.cap));
                if (save)
                    CK(cudaMemcpy(data.data()+offset, l.cache, bytes, cudaMemcpyDeviceToHost));
                else
                    CK(cudaMemcpy(l.cache, data.data()+offset, bytes, cudaMemcpyHostToDevice));
                offset += bytes;
            }
        }
        if (offset != data.size()) throw runtime_error("snapshot layout");
    }
};
struct ServerEngine final : Glimmer {
    gguf_file file;
    Model m;
    Snapshot slots[4];
    uint64_t clock = 0;
    explicit ServerEngine(const string &path) : file(path.c_str()), m(file) { m.level=3; }
    int generate(const vector<int> &ids, int limit, bool cache, const function<bool(int,int)> &emit) override {
        int n = ids.size(), hit = 0, id = -1;
        if (n<1 || n>CTX || limit<1 || limit>CTX-n+1) throw runtime_error("context");
        Snapshot *best = nullptr;
        for (auto &slot : slots) {
            int count = slot.prefix.size();
            if (cache && count>hit && count<n && equal(slot.prefix.begin(),slot.prefix.end(),ids.begin())) {
                best=&slot;
                hit=count;
            }
        }
        if (best) {
            best->transfer(m,false);
            best->age=++clock;
        }
        int boundary=min(65536, ((n-1)/B)*B);
        for(int j=hit;j<n;j+=B) {
            int rows=min(B,n-j);
            id=m.run(ids.data()+j,rows,j,j+rows==n);
            if (cache && j+rows==boundary && boundary>hit) {
                Snapshot tmp;
                tmp.prefix.assign(ids.begin(),ids.begin()+boundary);
                tmp.data.resize(2ull*sizeof(KV)*(13*boundary + 39*min(boundary,2048+B)));
                tmp.transfer(m,true);
                tmp.age=++clock;
                // Keep two long one-token warmups independent of ordinary chats.
                // Otherwise a few short prompts can evict both system prefixes.
                auto first = begin(slots) + ((limit == 1 && n >= 4096) ? 0 : 2);
                auto victim=min_element(first,first+2,
                    [](const Snapshot&a,const Snapshot&b){return a.age<b.age;});
                *victim=move(tmp);
            }
        }
        for(int i=0;i<limit;++i) {
            if (!emit(id,hit) || i+1==limit) break;
            id=m.run(&id,1,n+i,true,false,true);
        }
        return hit;
    }
};
Glimmer *load_glimmer(const string &path) { return new ServerEngine(path); }
