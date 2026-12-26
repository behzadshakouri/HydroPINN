// Forward-only acceptance bridge for Q/W/R attribution. No optimizer, fit,
// calibration or coalition-run entry point. Existing bundles are read-only.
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
 if(argc!=4)throw std::invalid_argument("Pass BUNDLE SELECTION_JSON NEW_REPORT_JSON (preflight only)");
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
 // Verify selected contexts without targets or model calls. No posthoc replacement.
 for(auto x:targets)(void)capture(rows,index,contexts,rain,x);
 for(auto x:donors)(void)capture(rows,index,contexts,rain,x);
 std::map<int64_t,double> saved;const auto& results=artifacts.results.at(approach);
 for(size_t i=0;i<results.x.size();++i)saved.emplace(static_cast<int64_t>(results.x[i])-1,results.y_pred.at(i));
 std::vector<int64_t> checked=donors;for(size_t i=0;i<12;++i)checked.push_back(targets[i*127/11]);
 QJsonArray parity;double maxAbs=0,maxSaved=0;size_t futureChecks=0,determinismChecks=0;
 const auto donor=capture(rows,index,contexts,rain,donors.front());
 const auto recipient=capture(rows,index,contexts,rain,targets.front());
 for(auto origin:checked){
  const auto actual=capture(rows,index,contexts,rain,origin);const auto assembly=assembleAttribution(actual,donor,7,r);const double got=predict(assembly);
  const bool ref=origin<=c.train_end_x;
  if(ref){const auto empty=assembleAttribution(recipient,actual,0,r);if(predict(empty)!=got)throw std::runtime_error("All-reference coalition differs from its original context");}
  std::vector<HourlyRow> prefix;for(const auto& row:rows)if(row.x<=origin)prefix.push_back(row);
  const double expected=production.predictAt(prefix,origin),diff=std::abs(got-expected);
  if(!std::isfinite(got)||!std::isfinite(expected)||diff>1e-7+1e-6*std::abs(expected))throw std::runtime_error("Adapter/production parity failed at "+std::to_string(origin)+" diff="+std::to_string(diff));
  maxAbs=std::max(maxAbs,diff);double sd=0;
  if(!ref){if(!saved.count(origin))throw std::runtime_error("Explained origin lacks saved prediction");sd=std::abs(got-saved.at(origin));if(sd>1e-5+1e-5*std::abs(saved.at(origin)))throw std::runtime_error("Export parity failed");maxSaved=std::max(maxSaved,sd);}
  if(predict(assembly)!=got)throw std::runtime_error("Nondeterministic eval forward");++determinismChecks;
  if(parity.empty()){
   auto changed=rows;for(auto& row:changed)if(row.x>origin){row.observed_runoff_mm_per_hour=999;row.precipitation_mm_per_hour=999;row.pet_mm_per_hour=999;}
   if(production.predictAt(changed,origin)!=expected)throw std::runtime_error("Future input changed original prediction");
   const auto prefixContexts=causalPhysicalOriginContexts(prefix,forecastPhysics(c));HourlyIndex pi(prefix);
   auto strict=capture(prefix,pi,prefixContexts,rain,origin);
   if(predict(assembleAttribution(strict,donor,7,r))!=got)throw std::runtime_error("Cached context used a future/target row");futureChecks+=2;
  }
  QJsonObject row;row["origin_x"]=static_cast<double>(origin);row["train_reference"]=ref;row["adapter"]=got;row["production_target_free"]=expected;row["abs_difference"]=diff;if(!ref)row["export_abs_difference"]=sd;parity.append(row);
 }
 // Synthetic failures at the tensor->inverse transform->clip boundary.
 size_t rejects=0;for(double x:{NAN,INFINITY,-INFINITY}){try{finish(forecastTargetMode(c),torch::tensor({x},torch::kFloat64),.1,metadata.qRef);}catch(const std::exception&){++rejects;}}
 if(rejects!=3||finish(forecastTargetMode(c),torch::tensor({-1000.},torch::kFloat64),.1,metadata.qRef)!=0)throw std::runtime_error("Finite-before-clip/negative-output fixture failed");
 QJsonObject out;out["status"]="PASS_PREFLIGHT_ONLY_NO_ATTRIBUTION_RUN";out["approach"]=QString::fromStdString(approach);out["selected_contexts_validated"]=136;out["production_parity_checks"]=static_cast<int>(checked.size());out["max_abs_adapter_production"]=maxAbs;out["max_abs_export"]=maxSaved;out["target_free_future_checks"]=static_cast<int>(futureChecks);out["determinism_checks"]=static_cast<int>(determinismChecks);out["raw_nonfinite_rejections"]=static_cast<int>(rejects);out["negative_raw_reconstructed_zero"]=true;out["parity"]=parity;out["qref"]=metadata.qRef;
 const auto encoded=QJsonDocument(out).toJson(QJsonDocument::Indented);const int fd=::open(argv[3],O_WRONLY|O_CREAT|O_EXCL,0644);if(fd<0)throw std::runtime_error("Cannot exclusively create report");
 const auto n=::write(fd,encoded.data(),encoded.size());::close(fd);if(n!=encoded.size())throw std::runtime_error("Report write failed");
 std::cout<<"PASS "<<approach<<" contexts=136 production_parity=20 max_abs="<<std::setprecision(17)<<maxAbs<<" no fit/SHAP run\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
