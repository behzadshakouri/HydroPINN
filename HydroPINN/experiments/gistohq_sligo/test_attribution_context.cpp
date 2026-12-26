#include "hydrofusion_attribution_context.h"
#include <iostream>
#include <functional>
using namespace hydrofusion;
int main(){try{
 int checks=0;auto require=[&](bool b){if(!b)throw std::runtime_error("Attribution fixture check failed "+std::to_string(checks+1));++checks;};
 auto rejected=[&](std::function<void()> f){try{f();}catch(const std::exception&){++checks;return;}throw std::runtime_error("Invalid fixture accepted");};
 auto make=[](int origin,float q,double p,double rain){AttributionContext c;c.origin=origin;for(int t=0;t<24;++t){AttributionStep s; s.base.fill(.1f);for(int j=0;j<14;++j)s.base[j]=q;s.base[19]=p;s.observedQ=q;s.pet=p;s.radar=rain;s.weather={origin-23+t,origin-24+t,origin-23+t,30,.2,.15,{.4,.5,1,.1}};c.steps.push_back(s);}return c;};
 auto a=make(1000,2,.02,1),b=make(600,1,.01,.2);AttributionRecipe r;r.physics={.5,.1,.6,.8};r.qref=.2;r.persistenceOverride=true;
 auto full=assembleAttribution(a,b,7,r),donor=assembleAttribution(a,b,0,r);
 require(full.reference==2&&donor.reference==1);require(full.features.size()==24*26);
 require(assembleAttribution(a,a,0,r).features==full.features);
 auto onlyQ=assembleAttribution(a,b,1,r);require(onlyQ.reference==2&&onlyQ.features[14]==b.steps[0].base[14]);
 auto onlyW=assembleAttribution(a,b,2,r);require(onlyW.features[0]==1&&onlyW.features[14]==a.steps[0].base[14]);
 require(assembleAttribution(a,b,4,r).features[25]==1);
 require(full.features[24]!=donor.features[24]); // Q-dependent current log error
 require(assembleAttribution(a,b,4,r).features[21]!=donor.features[21]); // radar -> next mean
 r.zeroChannels=true;auto plain=assembleAttribution(a,b,7,r);for(int t=0;t<24;++t)for(int j=20;j<25;++j)require(plain.features[t*26+j]==0);
 r.zeroChannels=false;r.persistenceOverride=false;r.reliability=true;require(assembleAttribution(a,b,7,r).reference!=2);
 r.physicalOnly=true;r.physicalChannels=false;r.reliability=false;
 require(assembleAttribution(a,b,7,r).reference==assembleAttribution(a,b,6,r).reference);
 require(assembleAttribution(a,b,0,r).features.size()==24*21);
 // Regression: donor state age must not be transplanted to an earlier issue.
 auto older=make(200,1,.01,.2),later=make(600,1,.01,.2);
 for(auto& step:later.steps)step.weather.segment_age_hours=400;
 r.physicalChannels=true;
 rejected([&]{assembleAttribution(older,later,0,r);});
 require(assembleAttribution(a,later,0,r).reference==assembleAttribution(later,later,0,r).reference);
 rejected([&]{assembleAttribution(a,b,8,r);});
 for(int kind=0;kind<8;++kind){auto broken=a;
  if(kind==0)broken.origin=77015;
  if(kind==1)broken.steps.pop_back();
  if(kind==2)broken.steps[0].base[1]=NAN;
  if(kind==3)broken.steps[0].radar=INFINITY;
  if(kind==4)broken.steps[0].observedQ=-1;
  if(kind==5)broken.steps[0].weather.ledger_at_origin.fastStorage=NAN;
  if(kind==6)broken.steps[0].weather.rainfall_release_x=99999;
  if(kind==7)broken.steps[0].pet=-1;
  rejected([&]{assembleAttribution(broken,b,7,r);});
 }
 rejected([&]{attributionFloat(std::numeric_limits<double>::max());});
 std::cout<<"PASS context_checks="<<checks<<" no model fit or real input\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
