#pragma once
// Read-only, grouped Q / released-weather-state / issued-radar attribution.
// All derived physical channels and references are reassembled after masking.
// No tensors, model training, observed targets or input-file readers here.
#include "hydrofusion_reliability_reference.h"
#include <array>
#include <vector>
namespace hydrofusion {
struct AttributionStep {
    std::array<float,20> base{}; // production-rounded: 14 Q features, then 6 weather
    double observedQ=0,pet=0,radar=0;
    CausalPhysicalOriginContext weather;
};
struct AttributionContext {int64_t origin=0; std::vector<AttributionStep> steps;};
struct AttributionRecipe {
    bool physicalOnly=false,physicalChannels=true,zeroChannels=false;
    bool reliability=false,persistenceOverride=false,holdRadar=true;
    CausalPhysicsParams physics;
    double qref=1;
};
struct AttributionAssembly {std::vector<float> features;double reference=0;};
inline float attributionFloat(double x){
    if(!std::isfinite(x)||std::abs(x)>std::numeric_limits<float>::max())throw std::invalid_argument("Nonfinite/out-of-float attribution input");
    return static_cast<float>(x);
}
inline void validateAttributionContext(const AttributionContext& c){
    if(c.origin<95||c.origin>=kSealStartX-1||c.steps.size()!=24)throw std::invalid_argument("Attribution requires presealed 24-step context");
    for(size_t t=0;t<c.steps.size();++t){const auto& s=c.steps[t];
        for(size_t j=0;j<20;++j)if(!std::isfinite(s.base[j]) || (j!=12&&j!=13&&j!=15&&s.base[j]<0))throw std::invalid_argument("Invalid attribution base feature");
        if(!std::isfinite(s.observedQ)||s.observedQ<0||!std::isfinite(s.pet)||s.pet<0||!std::isfinite(s.radar)||s.radar<0)throw std::invalid_argument("Invalid attribution raw Q/PET/radar");
        const auto h=c.origin-23+static_cast<int64_t>(t);const auto& w=s.weather;
        if(w.origin_x!=h||w.rainfall_valid_end_x<0||w.rainfall_valid_end_x>w.rainfall_release_x||w.rainfall_release_x>h||h-w.rainfall_valid_end_x>168||w.segment_age_hours<0||w.segment_age_hours>h)throw std::invalid_argument("Invalid attribution clock");
        const auto& l=w.ledger_at_origin;
        if(!std::isfinite(w.current_hour_mean)||w.current_hour_mean<0||!std::isfinite(w.next_hour_mean)||w.next_hour_mean<0||!std::isfinite(l.fastStorage)||l.fastStorage<0||!std::isfinite(l.slowStorage)||l.slowStorage<0||!std::isfinite(l.inputVolume)||l.inputVolume<0||!std::isfinite(l.outflowVolume)||l.outflowVolume<0)throw std::invalid_argument("Invalid attribution physical state");
    }
}
inline AttributionAssembly assembleAttribution(const AttributionContext& actual,const AttributionContext& background,unsigned mask,const AttributionRecipe& r){
    if(mask>7)throw std::invalid_argument("Invalid Q/W/R coalition");
    validateAttributionContext(actual);validateAttributionContext(background);validateCausalPhysics(r.physics);validateQRef(r.qref);
    const auto& Q=(mask&1)?actual:background;const auto& W=(mask&2)?actual:background;const auto& R=(mask&4)?actual:background;
    AttributionAssembly out;
    for(size_t t=0;t<24;++t){
        const auto h=actual.origin-23+static_cast<int64_t>(t);auto w=W.steps[t].weather;
        // Attribution-only relative-lag alignment, keeping provenance outside this
        // pure function. State, completed forcing and segment age remain together.
        const auto delta=h-w.origin_x;w.origin_x=h;w.rainfall_valid_end_x+=delta;w.rainfall_release_x+=delta;
        // The same production step acts on a copy, never the committed weather state.
        if(r.holdRadar){auto state=w.ledger_at_origin;w.next_hour_mean=stepCausalReservoirHourMean(state,std::max(0.,R.steps[t].radar-W.steps[t].pet),r.physics);}
        for(size_t j=0;j<20;++j)out.features.push_back(j<14?Q.steps[t].base[j]:W.steps[t].base[j]);
        if(r.physicalChannels){
            const auto fields=physicalContextChannels(Q.steps[t].base[0],r.qref,w,r.zeroChannels?"zero25":"anchored25");
            for(double v:fields)out.features.push_back(attributionFloat(v));
        }
        out.features.push_back(attributionFloat(r.holdRadar?R.steps[t].radar:0.));
        if(t==23){
            if(r.physicalOnly)out.reference=w.next_hour_mean;
            else if(r.persistenceOverride||r.zeroChannels)out.reference=Q.steps[t].observedQ;
            else if(r.reliability)out.reference=reliabilityAnchoredReference(Q.steps[t].observedQ,r.qref,w).value;
            else out.reference=dischargeAnchoredPhysicalReference(Q.steps[t].observedQ,w);
        }
    }
    if(!std::isfinite(out.reference)||out.reference<0)throw std::runtime_error("Nonfinite attribution reference");
    return out;
}
} // namespace hydrofusion
