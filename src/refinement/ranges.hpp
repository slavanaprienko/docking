#pragma once

#include <algorithm>
#include <cstddef>
#include <future>
#include <vector>

namespace dock::refine {

// Each task owns an interval of complete poses or atoms. The order of all
// floating-point reductions inside an interval is independent of thread count.
template<class F>
void ranges(std::size_t count, std::size_t threads, F work) {
    auto workers = std::min({count, threads, std::size_t{16}});
    if (workers <= 1) {
        work(0, count);
        return;
    }
    std::vector<std::future<void>> futures;
    futures.reserve(workers - 1);
    for (std::size_t i = 1; i < workers; ++i)
        futures.push_back(std::async(std::launch::async, work, i * count / workers,
                                     (i + 1) * count / workers));
    work(0, count / workers);
    for (auto& f : futures)
        f.get();
}

} // namespace dock::refine
