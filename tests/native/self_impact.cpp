// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void translatedBodyBound()
{
    dbs_session s(1);
    const double body[] = {0,0,0, -.2,-.2,-.2, .2,-.2,-.2, 0,.2,-.2};
    const uint32_t bodyFaces[] = {0,1,2, 0,2,3, 0,3,1, 1,3,2};
    require(dbs_add_body(&s,body,4,bodyFaces,4),s.message);
    const double xyz[] = {-.02,-.02,.4, .02,-.02,.4, 0,.02,.4};
    const double rest[] = {0,0,0, .04,0,0, .02,.04,0};
    const double metric[] = {0,0,.04,0,.02,.04};
    const uint8_t locked[] = {0,0,0};
    const uint32_t face[] = {0,1,2}, fabricId[] = {0};
    const dbs_fabric fabric = {3000,3000,25,.000006,.1,.3,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,3,face,metric,1,fabricId,&fabric,1),s.message);
    require(dbs_start(&s,-9.81,-INFINITY,.012),s.message);
    cf::PreparedDat prepared;
    unsigned checked = 0;
    s.scene.preparedObserver = [&](const cf::PreparedDat& bounds, const cf::ContactBatch&) { prepared = bounds; };
    s.scene.detectionObserver = [&](const cf::PreparedDat& bounds, const cf::ContactBatch&, bool, bool) {
        if (prepared.reference.size() == 0) return;
        for (auto v : s.scene.topology.colors.ids)
        {
            const double moved = cf::length(bounds.reference.get(v) - prepared.reference.get(v));
            require(bounds.boundRadius(v) + moved <= prepared.boundRadius(v) + 1e-12,
                    "Moving a cloth bound's center enlarged its body clearance");
            ++checked;
        }
    };
    for (unsigned step = 0; step < 12; ++step)
        require(dbs_step(&s,1./120),s.message);
    require(checked > 0,"Body-bound reuse was not exercised");
}

int main()
{
    try
    {
        translatedBodyBound();
        std::cout << "Cloth motion bounds passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
