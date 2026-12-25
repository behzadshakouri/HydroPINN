// Tests for the loss-based PINN (variant P1) in models/daily_five_methods.h.
//   test_daily_pinn
#include "../models/daily_five_methods.h"
#include <iostream>
using namespace hydro_daily;
static int failures=0,checks=0;
#define CHECK(c) do{++checks;if(!(c)){std::cerr<<"FAIL line "<<__LINE__<<": "#c"\n";++failures;}}while(0)
static bool sameSeries(const std::vector<double>& a,const std::vector<double>& b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i){if(std::isnan(a[i])!=std::isnan(b[i]))return false;if(!std::isnan(a[i])&&a[i]!=b[i])return false;}return true;}
static double nseOf(const std::vector<double>& o,const std::vector<double>& p,const std::vector<size_t>& rows){double m=0;for(auto r:rows)m+=o[r];m/=rows.size();double a=0,b=0;for(auto r:rows){a+=(o[r]-p[r])*(o[r]-p[r]);b+=(o[r]-m)*(o[r]-m);}return 1-a/b;}
int main(){
    const WaterBalanceParams P{0.13250693065723673,387.1186154769636,4.0,2.5,0.6876767656207444,230.0,0.714410703346211,0.002,0.002};
    const int N=3000;std::vector<double> rain(N);std::vector<int> doy(N),year(N);
    for(int t=0;t<N;++t){rain[t]=std::max(0.,8*std::sin(0.07*t)*std::sin(0.011*t)+3*std::sin(0.31*t));doy[t]=(t%365)+1;year[t]=2000+t/365;}
    // 1. the state-returning simulation equals the closed one for discharge, and the P1 balance closes on the process model's own states (Step 0 of the study:
    //    ET taken from the current-day storage is an approximation, so the residual is small but not zero)
    const auto q=simulateWaterBalance(P,rain,doy);const auto st=simulateWaterBalanceStates(P,rain,doy);
    CHECK(sameSeries(q,st.q));
    {double sq=0,sm=0,mq=0;for(int t=0;t<N;++t)mq+=q[t];mq/=N;for(int t=0;t<N;++t)sm+=std::pow(q[t]-mq,2);const double sdq=std::sqrt(sm/N);
     const double cs=2*M_PI/365.25;for(int t=1;t<N;++t){double etc=std::max(P[3]+P[4]*std::cos(cs*(doy[t]-P[5])),0.);const double et=std::min(etc*st.S[t]/P[1],st.S[t]);
         const double r=(st.S[t]+st.F[t]+st.G[t])-(st.S[t-1]+st.F[t-1]+st.G[t-1])-(rain[t]-et-q[t]);sq+=r*r;}
     const double rms=std::sqrt(sq/(N-1));std::cout<<"P1 residual rms on true states: "<<rms<<" mm/day = "<<100*rms/sdq<<"% of sd(Q)\n";CHECK(rms/sdq<0.05);}
    // 2. training: deterministic, finite, rain-only, lambda matters, and the penalised net is competitive on a synthetic truth
    WaterBalanceParams Qp=P;Qp[1]=250;Qp[6]=0.5;Qp[0]=0.05;const auto truth=simulateWaterBalance(Qp,rain,doy);std::vector<double> qObs(N);for(int i=0;i<N;++i)qObs[i]=truth[i]/24.;
    std::vector<bool> fit(N);for(int i=0;i<N;++i)fit[i]=year[i]<=2005;std::vector<size_t> score;for(int i=0;i<N;++i)if(year[i]>2005&&i>=kSpinUpDays)score.push_back(i);
    for(int lstm=0;lstm<2;++lstm){
        const int ep=lstm?25:120;const double lam=lstm?kPinnLambdaLstm:kPinnLambdaFfn;
        const auto a=trainDailyPinn(lstm,42,rain,doy,qObs,fit,P,lam,ep),b=trainDailyPinn(lstm,42,rain,doy,qObs,fit,P,lam,ep),c=trainDailyPinn(lstm,42,rain,doy,qObs,fit,P,0.,ep);
        const double na=nseOf(qObs,a,score),nc=nseOf(qObs,c,score);std::cout<<(lstm?"LSTM":"FFN ")<<"-PINN synthetic holdout NSE: lambda "<<lam<<" -> "<<na<<",  lambda 0 -> "<<nc<<"\n";
        CHECK(sameSeries(a,b));CHECK(!sameSeries(a,c));CHECK(na>0.3);for(size_t r:score)CHECK(a[r]>=0&&std::isfinite(a[r]));
        auto q2=qObs;for(int i=0;i<N;++i)if(year[i]>2005)q2[i]=qObs[i]*3+1;CHECK(sameSeries(a,trainDailyPinn(lstm,42,rain,doy,q2,fit,P,lam,ep)));   // no observed flow after the fit window is used
    }
    // 3. driver: both PINN methods through runDailyMethod (calibrates the physics on the fit window only)
    {DailyTable t;t.rain=rain;t.doy=doy;t.year=year;t.q=qObs;for(int i=0;i<N;++i)t.date.push_back("2000-01-01");FiveMethodOptions o;o.seeds={42,43};o.epochsOverride=30;
     for(auto m:{DailyMethod::FfnPinn,DailyMethod::LstmPinn}){const auto r=runDailyMethod(t,m,2005,2006,2008,o);std::cout<<r.description<<": NSE "<<r.run.overall.nse<<" PBIAS "<<r.run.overall.pbias<<"\n";
        CHECK(std::isfinite(r.run.overall.nse)&&r.run.overall.n>700);CHECK(r.haveParameters&&r.perSeed.size()==2&&methodIsNeural(m)&&methodIsPinn(m));}
     CHECK(!methodIsPinn(DailyMethod::Ffn)&&!methodIsPinn(DailyMethod::LstmHybrid));}
    std::cout<<(failures?"FAILED ":"ALL TESTS PASSED ")<<(checks-failures)<<"/"<<checks<<" checks\n";return failures?1:0;
}
