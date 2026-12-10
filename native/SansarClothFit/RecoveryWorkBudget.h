// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "FitWorkCheckpoint.h"
namespace SansarClothFit {
// Count synchronous solver work, not time spent waiting between worker turns.
// Deliberately outside scene snapshots: rollback must not replenish the budget.
struct RecoveryWorkScope {
    const VbdScene& scene;
    double& seconds;
    bool enabled;
    VbdScene::WorkClock::time_point started=scene.recoveryWorkTime();
    double elapsed() const {
        return enabled?std::chrono::duration<double>(scene.recoveryWorkTime()-started).count():0;
    }
    ~RecoveryWorkScope(){seconds+=elapsed();}
};
}
