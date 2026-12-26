// Bounded forward-only Q/W/R coalition export after separate native acceptance.
// No optimizer, fitting, calibration or SHAP fitting. Existing bundles are read-only.
#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "hydrofusion_attribution_context.h"
#include <QJsonArray>
#include <QFile>
#include <iostream>
#include <iomanip>
#include <fcntl.h>
#include <unistd.h>
using namespace hydrofusion;
namespace {
std::vector<int64_t> readIds(const QJsonObject& doc,const char* key,size_t count){
 const auto a=doc[key].toArray();if(a.size()!=static_cast<int>(count))throw std::invalid_argument("Selection count mismatch");
 std::vector<int64_t> out;
 for(const auto& v:a){const double x=v.toDouble(-1);if(!v.isDouble()||!std::isfinite(x)||x!=std::floor(x)||x<95||x>=kSealStartX-1)throw std::invalid_argument("Invalid/presealed selection identity");out.push_back(static_cast<int64_t>(x));}
 if(!std::is_sorted(out.begin(),out.end())||std::adjacent_find(out.begin(),out.end())!=out.end())throw std::invalid_argument("Duplicate/unordered selection");return out;
}
AttributionContext capture(const std::vector<HourlyRow>& rows,const HourlyIndex& index,const std::map<int64_t,CausalPhysicalOriginContext>& contexts,const std::map<int64_t,PreissueRain>& rain,int64_t origin){
 AttributionContext out;out.origin=origin;
 if(origin<95||origin>=kSealStartX-1)throw std::invalid_argument("Invalid attribution origin");
 for(auto h=origin-23;h<=origin;++h){
  const auto sample=buildSample(index,rows,h,kSealStartX,false);
  if(!sample||!sample->predictor_availability_mask)throw std::invalid_argument("Missing native attribution history");
  const auto ri=index.rowForHour(h);if(!ri||!rain.count(h)||!contexts.count(h))throw std::invalid_argument("Missing released weather/radar context");
  auto tensor=featuresToTensorRow(sample->features).contiguous();AttributionStep s;
  std::copy(tensor.data_ptr<float>(),tensor.data_ptr<float>()+20,s.base.begin());
  s.observedQ=rows.at(*ri).observed_runoff_mm_per_hour;s.pet=rows.at(*ri).pet_mm_per_hour;s.radar=rain.at(h).rate;s.weather=contexts.at(h);
  const auto& rr=rain.at(h);if(rr.release>kRainEpochSeconds+h*3600||rr.valid!=kRainEpochSeconds+h*3600-600||rr.coverage<.75)throw std::invalid_argument("Late/unavailable attribution radar");
  out.steps.push_back(s);
 }
 validateAttributionContext(out);return out;
}
double finish(TargetMode mode,const torch::Tensor& target,double reference,double qref){
 if(target.numel()!=1||!torch::isfinite(target).all().item<bool>())throw std::runtime_error("Nonfinite raw attribution output before reconstruction/clipping");
 return reconstructQ(mode,reference,target.item<double>(),qref);
}
}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::invalid_argument("Pass BUNDLE SELECTION_JSON NEW_COALITION_CSV (coalition values only)");
 const std::string dir=argv[1];if(std::filesystem::exists(argv[3]))throw std::invalid_argument("Refusing existing preflight report");
 torch::set_num_threads(1);torch::NoGradGuard guard;
 QFile selection(argv[2]);if(!selection.open(QIODevice::ReadOnly))throw std::invalid_argument("Missing selection");QJsonParseError err;
 const auto doc=QJsonDocument::fromJson(selection.readAll(),&err);if(err.error!=QJsonParseError::NoError||!doc.isObject())throw std::invalid_argument("Malformed selection JSON");
 auto targets=readIds(doc.object(),"explained_origin_x",128),donors=readIds(doc.object(),"background_train_origin_x",8);
 auto artifacts=HydroArtifactLoader().loadForInference(dir);if(artifacts.models.size()!=1)throw std::invalid_argument("Exactly one model required");
 const auto approach=artifacts.models.begin()->first;const auto& c=artifacts.experiment.config;
 if(!isExtendedForecast(approach)||!c.hydrofusion_development_only||c.hydrofusion_synthetic_verification||c.lstm_sequence_length!=24||!forecastRecipeV5(c)||forecastRecipeV12(c)||c.hydrofusion_hidden_dropout!=0||c.train_end_x!=35064||c.validation_end_x!=77014)throw std::invalid_argument("Adapter scoped to inventoried radar arm");
 for(auto x:donors)if(x+1>c.train_end_x)throw std::invalid_argument("Reference context is not TRAIN-only");
 for(auto x:targets)if(x+1<=52608||x+1>c.validation_end_x)throw std::invalid_argument("Explained origin outside common evaluation window");
 HydroFusionForecastInference production(artifacts,dir,approach); // validates archive recipe/scalers/schema hashes
 const auto rows=loadPreparedNativeForForecast((std::filesystem::path(dir)/"native_input_manifest.json").string(),c.hydrofusion_native_manifest_sha256,c.validation_end_x,false);
 const HourlyIndex index(rows);const auto rain=loadBoundPreissueRain(c,std::filesystem::path(dir)/"preissue_rain.csv");
 const auto contexts=causalPhysicalOriginContexts(rows,forecastPhysics(c));
 const auto metadata=reloadHydroFusionMetadata((std::filesystem::path(dir)/"hydrofusion_metadata.txt").string());
 AttributionRecipe r;r.physicalOnly=approach=="pinn_causal_forecast";r.physicalChannels=forecastRecipeV4(c);r.zeroChannels=c.hydrofusion_context_recipe=="zero25";
 r.reliability=forecastRecipeV9(c);r.persistenceOverride=forecastRecipeV11(c);r.physics=forecastPhysics(c);r.qref=metadata.qRef;r.holdRadar=rainHold(c);
 ForecastNet net{nullptr};TensorScaler xs,ys;
 if(!r.physicalOnly){
  const auto& model=artifacts.models.at(approach);std::string bytes(model.bytes.begin(),model.bytes.end());std::istringstream in(bytes);torch::serialize::InputArchive archive,weights;archive.load_from(in);archive.read("weights",weights);
  net=ForecastNet(isRecurrentForecast(approach),forecastWidths(c),c.hydrofusion_ffn_activation=="silu",forecastChannels(c),parseForecastHistory(c.hydrofusion_history_hours,c.lstm_sequence_length),0);net->load(weights);net->eval();
  xs.importState(artifacts.scalers.at(approach).input);ys.importState(artifacts.scalers.at(approach).target);
 }
 auto predict=[&](const AttributionAssembly& a){
  if(!std::isfinite(a.reference))throw std::runtime_error("Nonfinite reference");
  if(r.physicalOnly)return a.reference;
  auto data=a.features;auto x=torch::from_blob(data.data(),{1,24,forecastChannels(c)},torch::kFloat32).clone();
  if(!torch::isfinite(x).all().item<bool>())throw std::runtime_error("Nonfinite attribution tensor");
  auto scaled=xs.transform(x);if(!torch::isfinite(scaled).all().item<bool>())throw std::runtime_error("Nonfinite scaled attribution tensor");
  const auto raw=net->forward(scaled);if(!torch::isfinite(raw).all().item<bool>())throw std::runtime_error("Nonfinite raw network output");
  return finish(forecastTargetMode(c),ys.inverseTransform(raw),a.reference,metadata.qRef);
 };

 // This is a model-agnostic coalition table, not the SHAP arithmetic. The
 // independent Python verifier computes the finite-background Shapley sum.
 std::map<int64_t,AttributionContext> captures;
 for(auto x:targets)captures.emplace(x,capture(rows,index,contexts,rain,x));
 for(auto x:donors)captures.emplace(x,capture(rows,index,contexts,rain,x));
 std::map<int64_t,double> saved;const auto& result=artifacts.results.at(approach);
 for(size_t i=0;i<result.x.size();++i)saved.emplace(static_cast<int64_t>(result.x[i])-1,result.y_pred.at(i));
 std::ostringstream csv;csv<<"origin_x,background_origin_x,mask,prediction_mm_h,reference_mm_h\n"<<std::setprecision(17);
 size_t calls=0;double maxSaved=0;
 for(auto origin:targets){
  if(!saved.count(origin))throw std::runtime_error("No saved full prediction for selected identity");
  for(auto background:donors){std::array<double,8> values{};
   for(unsigned mask=0;mask<8;++mask){
    const auto a=assembleAttribution(captures.at(origin),captures.at(background),mask,r);
    const auto y=predict(a);if(!std::isfinite(y)||y<0)throw std::runtime_error("Nonfinite/negative coalition result");
    values[mask]=y;++calls;
    if(mask==7){const auto d=std::abs(y-saved.at(origin));if(d>1e-5+1e-5*std::abs(saved.at(origin)))throw std::runtime_error("Full coalition/export mismatch");maxSaved=std::max(maxSaved,d);}
    csv<<origin<<','<<background<<','<<mask<<','<<y<<','<<a.reference<<'\n';
   }
   if(r.physicalOnly)for(unsigned mask=0;mask<8;mask+=2)if(values[mask]!=values[mask|1])throw std::runtime_error("Physical comparator depends on Q block");
  }
 }
 if(calls!=128*8*8)throw std::runtime_error("Unexpected coalition call count");
 const std::string encoded=csv.str();const int fd=::open(argv[3],O_WRONLY|O_CREAT|O_EXCL,0644);if(fd<0)throw std::runtime_error("Cannot exclusively create coalition table");
 size_t offset=0;while(offset<encoded.size()){const auto n=::write(fd,encoded.data()+offset,encoded.size()-offset);if(n<=0){::close(fd);throw std::runtime_error("Coalition table write failed");}offset+=n;}::close(fd);
 std::cout<<"PASS "<<approach<<" coalition_predictions="<<calls<<" max_abs_export="<<std::setprecision(17)<<maxSaved<<" no training\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
