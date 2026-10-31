// CPU DFlash2 proposals using the matching llama.cpp decoder and shared target head.
// The target's greedy decision is always authoritative.
struct Draft {
    llama_model *target, *small;
    llama_context *parent, *ctx;
    llama_batch_ext *batch;
    int taps[52], mask, top;
    vector<float> features;
    Draft(const char *path, const char *draft) : features(B * 5 * E) {
        auto mp = llama_model_default_params();
        ggml_backend_dev_t cpu[] = {nullptr};
        mp.devices = cpu;
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        target = llama_model_load_from_file(path, mp);
        small = llama_model_load_from_file(draft, mp);
        if (!target || !small || llama_model_target_layer_ids_n(small) != 5)
            throw runtime_error("DFlash2 metadata");
        auto cp = llama_context_default_params();
        cp.n_threads = cp.n_threads_batch = 12;
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = B;
        cp.offload_kqv = false;
        parent = llama_init_from_model(target, cp);
        if (!parent)
            throw runtime_error("draft parent context");
        cp.ctx_other = parent;
        cp.n_ctx = CTX;
        ctx = llama_init_from_model(small, cp);
        if (!ctx)
            throw runtime_error("draft context");
        batch = llama_batch_ext_init(ctx);
        llama_set_embeddings_nextn(ctx, true, false);
        char causal[16] = {};
        llama_model_meta_val_str(small, "dflash.attention.causal", causal, sizeof(causal));
        llama_set_causal_attn(ctx, string(causal) == "true");
        mask = llama_vocab_mask(llama_model_get_vocab(small));
        top = llama_model_dflash_selector_top_k(small);
        if (mask < 0 || top <= 0 || top * (top + 1) > E)
            throw runtime_error("DFlash2 selector");
        fill(taps, taps + 52, -1);
        for (int i = 0; i < 5; i++) {
            int layer = llama_model_target_layer_ids(small)[i];
            if (layer < 0 || layer >= 52)
                throw runtime_error("draft tap");
            taps[layer] = i;
            cerr << "tap=" << layer << endl;
        }
    }
    void put(int i, int pos) {
        llama_pos p[] = {pos, pos, pos, 0};
        if (i < 0 || !llama_batch_ext_set_pos(batch, i, p))
            throw runtime_error("draft position");
    }
    void process() {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            throw runtime_error("draft decode");
    }
    void inject(int pos, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++)
            put(llama_batch_ext_add_embd(batch, 0, {features.data() + i * 5 * E, 1, 5 * E}), pos + i);
        process();
    }
    void propose(int pos, int *ids, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++)
            put(llama_batch_ext_add_token(batch, 0, i ? mask : ids[0]), pos + i);
        process();
        const float *lattice = llama_get_embeddings_nextn(ctx);
        if (!lattice)
            throw runtime_error("no draft lattice");
        int pred = 0;
        for (int i = 1; i < n; i++) {
            const float *row = lattice + i * E, *scores = row + (1 + pred) * top;
            pred = max_element(scores, scores + top) - scores;
            ids[i] = int(row[pred]);
            if (ids[i] < 0 || ids[i] >= 2 * V)
                throw runtime_error("invalid proposal");
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1))
            throw runtime_error("draft rollback");
    }
    ~Draft() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_free(parent);
        llama_model_free(small);
        llama_model_free(target);
    }
};
