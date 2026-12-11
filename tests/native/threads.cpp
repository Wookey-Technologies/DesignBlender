// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include "../../native/threads.h"
#include <iostream>
#include <limits>
#include <memory>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

static std::unique_ptr<dbs_session> sheet(uint32_t side, uint32_t threads = 0, uint32_t frozen = 0)
{
    auto s = std::make_unique<dbs_session>(threads);
    require(bool(s->executor) == (threads != 0), "Automatic simulation started workers before knowing the garment size.");
    std::vector<double> xyz, rest, metric;
    std::vector<uint32_t> faces;
    for (uint32_t y = 0; y < side; ++y)
        for (uint32_t x = 0; x < side; ++x)
        {
            xyz.insert(xyz.end(), {.02*x, .02*y, 1});
            rest.insert(rest.end(), {.02*x, .02*y, 0});
            if (x+1 < side && y+1 < side)
            {
                const auto a = y*side+x, b = a+1, c = a+side, d = c+1;
                faces.insert(faces.end(), {a,b,d, a,d,c});
            }
        }
    for (auto v : faces)
        metric.insert(metric.end(), {rest[3*v], rest[3*v+1]});
    std::vector<uint8_t> locked(side*side, 0);
    std::fill_n(locked.begin(), frozen, 1);
    std::vector<uint32_t> fabrics(faces.size()/3, 0);
    const dbs_fabric fabric{3000,3000,25,.000006,.15,.3,.0006};
    require(dbs_set_cloth(s.get(), xyz.data(), rest.data(), locked.data(), side*side, faces.data(), metric.data(),
                          uint32_t(fabrics.size()), fabrics.data(), &fabric, 1), s->message);
    if(frozen)require(dbs_set_outfit(s.get()),s->message);
    require(dbs_start(s.get(), -9.81, -INFINITY, .012), s->message);
    return s;
}

#ifdef __APPLE__
using Priority = std::pair<qos_class_t, int>;

static Priority priority()
{
    qos_class_t qos = QOS_CLASS_UNSPECIFIED;
    int relative = 0;
    pthread_get_qos_class_np(pthread_self(), &qos, &relative);
    return {qos, relative};
}

static void priorities()
{
    std::exception_ptr error;
    std::thread caller([&] {
        try
        {
            require(pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, -3) == 0, "Could not prepare the simulation thread.");
            auto s = sheet(2, 1);
            Priority expected{QOS_CLASS_USER_INITIATED, 0};
            bool observed = false;
            s->scene.parallelFor = [&](uint32_t begin, uint32_t end, const auto& kernel) {
                observed = true;
                require(priority() == expected, "Simulation work used the wrong priority.");
                s->executor->run(begin, end, kernel);
            };
            require(dbs_step(s.get(), 1./120), s->message);
            require(observed && priority() == Priority{QOS_CLASS_DEFAULT, -3},
                    "Simulation changed the calling thread's priority.");
            require(!dbs_set_gravity(s.get(), std::numeric_limits<double>::quiet_NaN()), "Invalid gravity was accepted.");
            require(priority() == Priority{QOS_CLASS_DEFAULT, -3}, "A failed simulation call changed thread priority.");
            for (const auto before : {QOS_CLASS_UTILITY, QOS_CLASS_BACKGROUND})
            {
                require(pthread_set_qos_class_self_np(before, -3) == 0, "Could not prepare the simulation thread.");
                observed = false;
                require(dbs_step(s.get(), 1./120), s->message);
                require(observed && priority() == Priority{before, -3}, "Simulation did not restore thread priority.");
            }
            require(pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, -4) == 0,
                    "Could not prepare Blender's drawing priority.");
            expected = {QOS_CLASS_USER_INTERACTIVE, -4};
            observed = false;
            require(dbs_step(s.get(), 1./120), s->message);
            require(observed && priority() == expected, "Simulation lowered Blender's drawing priority.");

            std::atomic<int> created{0}, raised{0}, preserved{0}, restored{0};
            std::mutex mutex;
            std::condition_variable ready;
            int arrived = 0;
            const auto owner = std::this_thread::get_id();
            {
                cf::CpuExecutor executor(3, [&](auto work) {
                    const int index = created++;
                    return std::thread([&, index, work = std::move(work)] {
                        const Priority before{index ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_DEFAULT, -3};
                        pthread_set_qos_class_self_np(before.first, before.second);
                        work();
                        if (priority() == before)
                            ++restored;
                    });
                });
                executor.run(0, 3, [&](uint32_t) {
                    std::unique_lock<std::mutex> lock(mutex);
                    if (++arrived == 3)
                        ready.notify_all();
                    else
                        ready.wait(lock, [&] { return arrived == 3; });
                    if (std::this_thread::get_id() != owner)
                    {
                        raised += priority() == Priority{QOS_CLASS_USER_INITIATED, 0};
                        preserved += priority() == Priority{QOS_CLASS_USER_INTERACTIVE, -3};
                    }
                });
            }
            require(raised == 1 && preserved == 1 && restored == 2,
                    "Simulation workers did not preserve their priorities.");
        }
        catch (...)
        {
            error = std::current_exception();
        }
    });
    caller.join();
    if (error)
        std::rethrow_exception(error);
}
#endif

int main()
{
    try
    {
        using DesignBlender::clothThreads;
        for (const auto& size : std::vector<std::pair<uint32_t, uint32_t>>{
                 {0,1}, {1,1}, {9,1}, {18,1}, {31,1}, {32,2}, {47,2}, {48,4}, {59,4}, {63,4},
                 {64,8}, {72,8}, {132,8}, {250,8}, {514,8},
                 {1492,8}, {2047,8}, {2048,10}, {4982,10}, {15072,10}, {40114,10}})
            require(clothThreads(size.first, 14) == size.second, "A garment received the wrong thread count.");
        for (uint32_t cores : {0, 1, 2, 4, 14, 32})
        {
            uint32_t previous = 1;
            for (uint32_t points : {0u, 1u, 31u, 32u, 47u, 48u, 63u, 64u, 127u, 128u,
                                    255u, 256u, 511u, 512u, 1492u, 2047u, 2048u,
                                    4982u, 15072u, 40114u, std::numeric_limits<uint32_t>::max()})
            {
                const auto count = clothThreads(points, cores);
                require(count >= previous, "A larger garment received fewer threads.");
                require(count <= (cores > 2 ? cores - 2 : 1), "Automatic simulation left no room for Blender.");
                previous = count;
            }
        }
        require(clothThreads(40114, 0) == 1 && clothThreads(40114, 1) == 1 &&
                clothThreads(40114, 2) == 1 && clothThreads(40114, 4) == 2,
                "Small computers received the wrong thread count.");

        require(dbs_create(257) == nullptr, "An invalid explicit thread count was accepted.");
        for (uint32_t side : {2, 8, 46})
        {
            auto automatic = sheet(side);
            require(automatic->executor->threadCount() == clothThreads(side*side, std::thread::hardware_concurrency()),
                    "Automatic simulation did not use the garment's thread count.");
            require(dbs_step(automatic.get(), 1./120), automatic->message);
        }
        for(uint32_t frozen : {1000u, 2116u})
        {
            auto kept=sheet(46,0,frozen);
            require(kept->executor->threadCount()==clothThreads(2116-frozen,std::thread::hardware_concurrency()),
                    "Kept-still cloth increased the automatic thread count");
        }
        auto explicitCount = sheet(2, 3);
        require(explicitCount->executor->threadCount() == 3, "An explicit thread count was ignored.");
#ifdef __APPLE__
        priorities();
#endif
        std::cout << "Thread counts and automatic start passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
