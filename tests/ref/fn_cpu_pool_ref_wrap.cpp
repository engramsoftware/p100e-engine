// The CPU expert pool as it was before cpu overlap (fn_cpu_pool_ref.cpp = an earlier src/fn_cpu_pool.cpp,
// verbatim), compiled in its own namespace (p100e_ref) so p100e-fn-cpu-pool-ident-test can run it next to the current
// pool on the same jobs and compare the outputs byte for byte. Compile with the same flags as src/fn_cpu_pool.cpp.
#define p100e p100e_ref
#include "fn_cpu_pool_ref.cpp"
#undef p100e

// plain entry points (the job struct is layout-identical: the same header declares both)
void * fnref_new(int workers) { return new p100e_ref::fn_cpu_pool(workers); }
void fnref_free(void * p) { delete (p100e_ref::fn_cpu_pool *) p; }
void fnref_set_mode(void * p, int q8, bool k16, bool fast, int pf) { ((p100e_ref::fn_cpu_pool *) p)->set_mode(q8, k16, fast, pf); }
void fnref_set_sched(void * p, bool pipe) { ((p100e_ref::fn_cpu_pool *) p)->set_sched(pipe); }
void fnref_run(void * p, const float * x, int T, int E, int F, const void * jobs, int n_jobs) {
    auto * P = (p100e_ref::fn_cpu_pool *) p;
    P->submit(x, T, E, F, (const p100e_ref::fn_cpu_job *) jobs, n_jobs);
    P->wait();
}
