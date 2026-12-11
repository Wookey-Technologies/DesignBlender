// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace DesignBlender {
class ThreadPriority
{
public:
    ThreadPriority() noexcept
    {
#ifdef __APPLE__
        if (pthread_get_qos_class_np(pthread_self(), &previous, &relative) == 0 &&
            (previous == QOS_CLASS_DEFAULT || previous == QOS_CLASS_UTILITY || previous == QOS_CLASS_BACKGROUND))
            changed = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0;
#endif
    }
    ~ThreadPriority()
    {
#ifdef __APPLE__
        if (changed)
            pthread_set_qos_class_self_np(previous, relative);
#endif
    }
    ThreadPriority(const ThreadPriority&) = delete;
    ThreadPriority& operator=(const ThreadPriority&) = delete;

private:
#ifdef __APPLE__
    qos_class_t previous = QOS_CLASS_UNSPECIFIED;
    int relative = 0;
    bool changed = false;
#endif
};
} // namespace DesignBlender
