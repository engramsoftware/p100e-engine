#pragma once
#include <functional>
#include <vector>
#include <string>
struct Glimmer {
    virtual ~Glimmer() = default;
    virtual int generate(const std::vector<int>& ids, int limit, bool cache,
                         const std::function<bool(int,int)>& emit) = 0;
};
Glimmer *load_glimmer(const std::string &path);
