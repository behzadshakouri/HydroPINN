#pragma once
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QStringList>
#include <stdexcept>
#include <cmath>
struct WatershedDownloadRequest {
 QString site,station,longitude,latitude,areaM2,areaSource,start,end;
 bool discharge=true,strictQc=true;
 QStringList arguments(const QString& workspace) const {
  auto require=[](bool ok,const char* text){if(!ok)throw std::invalid_argument(text);};
  require(QRegularExpression("^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$").match(site).hasMatch(),"Enter a site ID using letters, digits, hyphens or underscores.");
  bool a=false,b=false,c=false;double lon=longitude.toDouble(&a),lat=latitude.toDouble(&b),area=areaM2.toDouble(&c);
  require(a&&b&&c&&std::isfinite(lon)&&std::isfinite(lat)&&std::isfinite(area)&&lon>=-180&&lon<=180&&lat>=-90&&lat<=90&&area>0,"Enter valid outlet coordinates and a finite positive catchment area in m².");
  require(!areaSource.trimmed().isEmpty(),"Document the source of the catchment area; it is not inferred from the gauge.");
  auto lo=QDateTime::fromString(start,Qt::ISODate),hi=QDateTime::fromString(end,Qt::ISODate);
  require(start.endsWith('Z')&&end.endsWith('Z')&&lo.isValid()&&hi.isValid()&&lo<hi,"Enter an increasing UTC study period ending in Z.");
  require(!discharge||QRegularExpression("^[0-9]{8,15}$").match(station).hasMatch(),"Enter the explicitly selected USGS station ID, or disable observed discharge.");
  if(discharge&&station=="01650800")require(hi<=QDateTime::fromString("2023-10-14T22:00:00Z",Qt::ISODate),"This project's Sligo Creek evaluation observations remain reserved. Choose an earlier period.");
  require(QDir::isAbsolutePath(workspace),"Choose an absolute workspace directory.");
  QStringList args={"data","run","--site-spec",QDir(workspace).filePath("site.yaml"),"--workspace",workspace,"--init-if-missing","--site-id",site,"--name",site,"--lon",longitude,"--lat",latitude,"--start",start,"--end",end,"--catchment-area-m2",areaM2,"--catchment-area-source",areaSource,"--export-hydropinn"};
  if(discharge)args<<"--station-id"<<station;else args<<"--no-discharge";
  if(strictQc)args<<"--require-qc-pass";
  return args;
 }
};
inline QJsonObject readReviewedWatershedManifest(const QString& directory,bool allowWarnings=false){
 QFile f(QDir(directory).filePath("manifest.json"));
 if(!f.open(QIODevice::ReadOnly)||f.size()>4*1024*1024)throw std::runtime_error("Missing or oversized HydroPINN export manifest.");
 QJsonParseError error;auto doc=QJsonDocument::fromJson(f.readAll(),&error);
 if(error.error!=QJsonParseError::NoError||!doc.isObject())throw std::runtime_error("Invalid HydroPINN export manifest.");
 auto m=doc.object();auto qc=m.value("source_package_qc_status").toString();
 if(m.value("schema_name")!="HydroPINNExport"||m.value("schema_version")!="1.2")throw std::runtime_error("Expected a GIStoOHQ HydroPINNExport1.2 package.");
 if(qc!="pass"&&!(allowWarnings&&qc=="warning"))throw std::runtime_error("Package QC must pass; warnings require explicit review. Failed, missing or unrun QC cannot be loaded here.");
 return m;
}
