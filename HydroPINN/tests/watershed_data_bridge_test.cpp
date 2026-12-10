#include "../watershed_data_request.h"
#include "../watershed_data_dialog.h"
#include <QApplication>
#include <QAction>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDialog>
#include <QLineEdit>
#include <QMainWindow>
#include <QTemporaryDir>
#include <QElapsedTimer>
#include <QFormLayout>
#include <QLabel>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QThread>
#include <iostream>
int main(int argc,char** argv){
 QApplication app(argc,argv);int tests=0;auto check=[&](bool ok,const char*m){++tests;if(!ok)throw std::runtime_error(m);};
 auto refuse=[&](auto f,const char*m){bool bad=false;try{f();}catch(const std::exception&){bad=true;}check(bad,m);};
 WatershedDownloadRequest r{"fixture","01234567","-77","39","1000000","fabricated","2020-01-01T00:00:00Z","2020-01-02T00:00:00Z",true,true};
 auto args=r.arguments("/tmp/workspace with spaces");check(args.contains("--require-qc-pass")&&args.contains("01234567"),"strict explicit station");check(args.contains("/tmp/workspace with spaces"),"argument boundary");
 auto b=r;b.areaM2="nan";refuse([&]{b.arguments("/tmp/x");},"nonfinite area");b=r;b.longitude="181";refuse([&]{b.arguments("/tmp/x");},"bad longitude");b=r;b.areaSource="";refuse([&]{b.arguments("/tmp/x");},"missing area provenance");b=r;b.site="../escape";refuse([&]{b.arguments("/tmp/x");},"bad site");b=r;b.station="";refuse([&]{b.arguments("/tmp/x");},"implicit gauge");b=r;b.end="2019-01-01T00:00:00Z";refuse([&]{b.arguments("/tmp/x");},"reversed dates");b=r;b.station="01650800";b.end="2024-01-01T00:00:00Z";refuse([&]{b.arguments("/tmp/x");},"reserved project observations");b=r;b.discharge=false;check(b.arguments("/tmp/x").contains("--no-discharge"),"weather only");
 QTemporaryDir temp;auto root=temp.path();QDir(root).mkdir("observations");auto write=[&](QString name,QByteArray bytes){QFile f(QDir(root).filePath(name));check(f.open(QIODevice::WriteOnly),"fixture output");f.write(bytes);};
 QByteArray csv="timestamp,PRECTOTCORR,T2M,RH2M,WS2M,ALLSKY_SFC_SW_DWN,EVPTRNS\n2020-01-01T00:00:00Z,24,10,50,2,1,58.8\n2020-01-01T01:00:00Z,24,10,50,2,1,\n";
 write("observations/temporal_1.csv",csv);write("variables.json",R"([{"name":"PRECTOTCORR","units":["mm/day"]},{"name":"T2M","units":["C"]},{"name":"RH2M","units":["%"]},{"name":"WS2M","units":["m/s"]},{"name":"ALLSKY_SFC_SW_DWN","units":["MJ/hr"]},{"name":"EVPTRNS","units":["MJ/m^2/day"]}])");
 QString digest=QString::fromLatin1(QCryptographicHash::hash(csv,QCryptographicHash::Sha256).toHex());
 QJsonObject manifest{{"schema_name","HydroPINNExport"},{"schema_version","1.2"},{"profile","water-balance-v1"},{"source_package_id","sha256:"+QString(64,'a')},{"source_failed_qc_rule_ids",QJsonArray{}},{"source_qc_policy_digests",QJsonObject{}},{"source_validation_policy_digests",QJsonObject{}},{"qc_gate","require_pass"},{"transformations_not_performed",QJsonArray{}},{"site_id","fabricated"},{"study_start","2020-01-01T00:00:00Z"},{"study_end","2020-01-01T01:00:00Z"},{"catchment_area_m2",1000000},{"catchment_area_source","synthetic fixture"},{"source_package_qc_status","pass"},{"assets",QJsonArray{QJsonObject{{"asset_id","sha256:"+digest},{"path","observations/temporal_1.csv"},{"sha256",digest}}}}};
 auto save=[&]{write("manifest.json",QJsonDocument(manifest).toJson());};save();
 QMainWindow window;QLineEdit path(&window),id(&window);QComboBox src(&window),profile(&window);path.setObjectName("HydroPackagePathEdit");id.setObjectName("HydroCatchmentIdEdit");src.setObjectName("HydroDataSourceCombo");src.addItems({"Synthetic","Hydro Package"});profile.setObjectName("HydroPackageProfileCombo");profile.addItems({"water-balance","rainfall-runoff"});
 selectDownloadedWatershedPackage(window,root);check(path.text()==root&&src.currentText()=="Hydro Package"&&profile.currentText()=="rainfall-runoff"&&id.text()=="fabricated","native selection");
 manifest["source_package_qc_status"]="warning";save();refuse([&]{selectDownloadedWatershedPackage(window,root);},"warning default");selectDownloadedWatershedPackage(window,root,true);check(true,"explicit warning");
 for(auto status:{"fail","not_run","unknown"}){manifest["source_package_qc_status"]=status;save();refuse([&]{selectDownloadedWatershedPackage(window,root,true);},"failed/unrun QC");}
 manifest["source_package_qc_status"]="pass";save();write("observations/temporal_1.csv",csv+"tamper");refuse([&]{selectDownloadedWatershedPackage(window,root);},"hash mismatch");write("observations/temporal_1.csv",csv);
 installWatershedDataWorkflow(window);auto* action=window.findChild<QAction*>("GetWatershedDataAction");check(action,"data menu");action->trigger();auto* dialog=window.findChild<QDialog*>("WatershedDataDialog");check(dialog,"download dialog");action->trigger();check(window.findChildren<QDialog*>("WatershedDataDialog").size()==1,"one downloader per window");

 auto field=[&](const QString& name)->QLineEdit*{for(auto* form:dialog->findChildren<QFormLayout*>())for(int i=0;i<form->rowCount();++i){auto* item=form->itemAt(i,QFormLayout::LabelRole);auto* label=item?qobject_cast<QLabel*>(item->widget()):nullptr;if(label&&label->text()==name){auto* cell=form->itemAt(i,QFormLayout::FieldRole);return cell?qobject_cast<QLineEdit*>(cell->widget()):nullptr;}}throw std::runtime_error("missing form field");};
 auto button=[&](const QString& text)->QPushButton*{for(auto* b:dialog->findChildren<QPushButton*>())if(b->text()==text)return b;throw std::runtime_error("missing button");};
 auto wait=[&](auto predicate){QElapsedTimer t;t.start();while(!predicate()&&t.elapsed()<8000){app.processEvents();QThread::msleep(10);}check(predicate(),"background process outcome");};
 auto script=QString("#!/usr/bin/python3\nimport json,pathlib,shutil,sys,time\nsource=pathlib.Path(%1[0])\nif '--help' in sys.argv: print('fake data run help');sys.exit(0)\nprint('FAKE_RUNNING',flush=True)\nif (source/'delay').exists(): time.sleep(3)\nif (source/'fail').exists(): sys.exit(7)\nw=pathlib.Path(sys.argv[sys.argv.index('--workspace')+1])\n(w/'args.json').write_text(json.dumps(sys.argv[1:]))\nshutil.copytree(source,w/'hydropinn',dirs_exist_ok=True,ignore=shutil.ignore_patterns('jobs','backend.py','delay','fail'))\nprint('fake complete',flush=True)\n").arg(QString::fromUtf8(QJsonDocument(QJsonArray{root}).toJson(QJsonDocument::Compact)));
 write("backend.py",script.toUtf8());QFile::setPermissions(root+"/backend.py",QFile::ReadOwner|QFile::WriteOwner|QFile::ExeOwner);
 field("GIStoOHQ executable")->setText(root+"/backend.py");field("Downloads folder")->setText(root+"/jobs");field("Site ID")->setText("fabricated");field("Reviewed USGS station ID")->setText("01234567");field("Outlet longitude (degrees)")->setText("-77");field("Outlet latitude (degrees)")->setText("39");field("Catchment area (m²)")->setText("1000000");field("Area source / reference")->setText("synthetic");field("Study start (UTC)")->setText("2020-01-01T00:00:00Z");field("Study end (UTC)")->setText("2020-01-01T01:00:00Z");
 button("Check installation")->click();wait([&]{return button("Download and prepare")->isEnabled();});
 button("Download and prepare")->click();wait([&]{return button("Validate and use package")->isEnabled();});check(true,"background success");
 write("fail","1");button("Download and prepare")->click();wait([&]{return button("Download and prepare")->isEnabled();});check(!button("Validate and use package")->isEnabled(),"failed exit never ready");QFile::remove(root+"/fail");
 write("delay","1");auto* output=dialog->findChild<QPlainTextEdit*>();int previous=output->toPlainText().count("FAKE_RUNNING");button("Download and prepare")->click();wait([&]{return output->toPlainText().count("FAKE_RUNNING")>previous;});button("Cancel job")->click();wait([&]{return button("Download and prepare")->isEnabled();});check(!button("Validate and use package")->isEnabled(),"canceled job never ready");field("Site ID")->setText("must-not-change-frozen-request");button("Resume last request")->click();wait([&]{return button("Validate and use package")->isEnabled();});check(true,"old cancel timer does not kill resumed request");QFile::remove(root+"/delay");
 save();temp.setAutoRemove(false);std::cout<<"PASS "<<tests<<" request/native-import/UI checks\nFIXTURE:"<<root.toStdString()<<"\n";
}
