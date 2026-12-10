#include "watershed_data_dialog.h"
#include "watershed_data_request.h"
#include "dataset/gistohq_package_adapter.h"
#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDialog>
#include <QFileDialog>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QSettings>
#include <QSet>
#include <QStandardPaths>
#include <QTimer>
#include <QUuid>
#include <QVBoxLayout>
namespace {
void validateAssetHashes(const QString& root,const QJsonObject& m){
 const QString base=QFileInfo(root).canonicalFilePath()+QDir::separator();auto assets=m.value("assets").toArray();
 if(assets.isEmpty())throw std::runtime_error("The export contains no temporal assets.");
 QSet<QString> declared,canonical;
 for(auto v:assets){auto a=v.toObject();QString name=a.value("path").toString();QFile f(QDir(root).filePath(name));QString path=QFileInfo(f).canonicalFilePath();
  if(!QRegularExpression("^observations/temporal_[1-9][0-9]*\\.csv$").match(name).hasMatch()||declared.contains(name)||canonical.contains(path)||QDir::isAbsolutePath(name)||!path.startsWith(base)||!f.open(QIODevice::ReadOnly))throw std::runtime_error("Unsafe or missing export asset.");
  declared.insert(name);canonical.insert(path);
  QCryptographicHash hash(QCryptographicHash::Sha256);if(!hash.addData(&f)||QString::fromLatin1(hash.result().toHex())!=a.value("sha256").toString())throw std::runtime_error("Export asset checksum mismatch.");
 }
 int seen=0;for(const auto& info:QDir(QDir(root).filePath("observations")).entryInfoList(QDir::Files)){if(info.fileName().startsWith("temporal_")&&info.suffix()=="csv"){++seen;if(!declared.contains("observations/"+info.fileName()))throw std::runtime_error("Unlisted temporal file in export.");}}
 if(seen!=declared.size())throw std::runtime_error("Export temporal support does not match the manifest.");
}
QJsonObject reviewedNativePackage(const QString& directory,bool allowWarnings){
 auto manifest=readReviewedWatershedManifest(directory,allowWarnings);validateAssetHashes(directory,manifest);
 auto prepared=prepareGisToOhqPackage(directory.toStdString(),false);
 if(prepared.model_rows.empty())throw std::runtime_error("The export has no compatible hourly model rows.");
 return manifest;
}
class DownloadDialog : public QDialog {
 QProcess process;QTimer timeout;QPlainTextEdit* log;QLabel* status;QPushButton *start,*resume,*cancel,*use;
 QLineEdit *command,*parent,*site,*station,*lon,*lat,*area,*source,*begin,*end;
 QCheckBox *flow,*warnings;QString job,program;QStringList frozen;bool canceled=false,checking=false;quint64 generation=0;QMainWindow& window;
 QLineEdit* field(QFormLayout* form,const QString& label,const QString& value={}){auto* p=new QLineEdit(value,this);form->addRow(label,p);return p;}
 void running(bool value){start->setEnabled(!value);resume->setEnabled(!value&&!frozen.isEmpty());cancel->setEnabled(value);use->setEnabled(false);}
 void stop(){if(process.state()==QProcess::NotRunning)return;canceled=true;status->setText("Stopping; partial downloads and cache will be retained.");const auto stopped=generation;process.terminate();QTimer::singleShot(2000,&process,[this,stopped]{if(generation==stopped&&process.state()!=QProcess::NotRunning)process.kill();});}
 void launch(){++generation;canceled=false;checking=false;running(true);status->setText("Downloading and packaging in the background…");log->appendPlainText("Workspace: "+job);process.start(program,frozen);timeout.start(3600000);}
 void reject() override {if(process.state()!=QProcess::NotRunning){stop();return;}QDialog::reject();}
 void closeEvent(QCloseEvent* e) override{if(process.state()!=QProcess::NotRunning){stop();e->ignore();}else e->accept();}
public:
 explicit DownloadDialog(QMainWindow& w):QDialog(&w),window(w){
  setObjectName("WatershedDataDialog");setWindowTitle("Get watershed data — GIStoOHQ");resize(760,760);auto* layout=new QVBoxLayout(this);
  auto* help=new QLabel("Download USGS observations and NASA POWER weather/PET through GIStoOHQ.\nNo QGIS is required for this data path. No model is trained automatically. Historical POWER weather is not an issue-time forecast.\nRequires an installed GIStoOHQ command (pip install -e /path/to/GIStoOHQ).",this);help->setWordWrap(true);layout->addWidget(help);
  auto* form=new QFormLayout;layout->addLayout(form);QSettings settings;
  command=field(form,"GIStoOHQ executable",settings.value("gistoohq/executable",QStandardPaths::findExecutable("ohqbuild")).toString());command->setObjectName("GistoohqExecutable");
  auto* check=new QPushButton("Check installation",this);form->addRow(check);
  parent=field(form,"Downloads folder",settings.value("gistoohq/downloadFolder",QDir::homePath()+"/HydroPINN-data").toString());auto* browse=new QPushButton("Choose downloads folder…",this);form->addRow(browse);
  site=field(form,"Site ID");station=field(form,"Reviewed USGS station ID");lon=field(form,"Outlet longitude (degrees)");lat=field(form,"Outlet latitude (degrees)");area=field(form,"Catchment area (m²)");source=field(form,"Area source / reference");
  begin=field(form,"Study start (UTC)");end=field(form,"Study end (UTC)");begin->setPlaceholderText("2020-01-01T00:00:00Z");end->setPlaceholderText("2020-12-31T23:00:00Z");
  flow=new QCheckBox("Include observed discharge (explicit gauge selection required)",this);flow->setChecked(true);form->addRow(flow);
  warnings=new QCheckBox("Allow warning-level package QC after review (failed or unrun QC is still rejected)",this);form->addRow(warnings);
  status=new QLabel("Enter the study area, dates and reviewed gauge. Each job has a one-hour wall limit.",this);status->setWordWrap(true);layout->addWidget(status);
  log=new QPlainTextEdit(this);log->setReadOnly(true);log->setMaximumBlockCount(2000);layout->addWidget(log);
  auto* buttons=new QHBoxLayout;layout->addLayout(buttons);start=new QPushButton("Download and prepare",this);resume=new QPushButton("Resume last request",this);cancel=new QPushButton("Cancel job",this);use=new QPushButton("Validate and use package",this);for(auto* b:{start,resume,cancel,use})buttons->addWidget(b);resume->setEnabled(false);cancel->setEnabled(false);use->setEnabled(false);
  process.setProcessChannelMode(QProcess::MergedChannels);auto env=QProcessEnvironment::systemEnvironment();env.insert("PYTHONUNBUFFERED","1");process.setProcessEnvironment(env);timeout.setSingleShot(true);
  connect(&process,&QProcess::readyReadStandardOutput,this,[this]{log->appendPlainText(QString::fromUtf8(process.readAllStandardOutput()));});
  connect(&timeout,&QTimer::timeout,this,[this]{log->appendPlainText("One-hour wall limit reached.");stop();});
  connect(&process,&QProcess::errorOccurred,this,[this](QProcess::ProcessError e){if(e==QProcess::FailedToStart){timeout.stop();running(false);status->setText("Could not start GIStoOHQ. Install it and select its ohqbuild executable.");log->appendPlainText(process.errorString());}});
  connect(&process,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),this,[this](int code,QProcess::ExitStatus exit){timeout.stop();running(false);log->appendPlainText(QString::fromUtf8(process.readAllStandardOutput()));if(checking){checking=false;status->setText(code==0&&exit==QProcess::NormalExit?"GIStoOHQ data command is available.":"GIStoOHQ command check failed; see the log.");return;}if(canceled||code!=0||exit!=QProcess::NormalExit){status->setText(canceled?"Canceled. Cache retained; no package was loaded.":"Download/package creation failed. Review the log; cache is retained.");return;}try{auto m=readReviewedWatershedManifest(QDir(job).filePath("hydropinn"),warnings->isChecked());validateAssetHashes(QDir(job).filePath("hydropinn"),m);use->setEnabled(true);resume->setEnabled(false);status->setText("Export checksums and QC accepted. Validate its native input contract before loading.");}catch(const std::exception& e){status->setText(QString::fromUtf8(e.what()));}});
  connect(start,&QPushButton::clicked,this,[this]{try{if(process.state()!=QProcess::NotRunning)return;WatershedDownloadRequest r{site->text().trimmed(),station->text().trimmed(),lon->text().trimmed(),lat->text().trimmed(),area->text().trimmed(),source->text().trimmed(),begin->text().trimmed(),end->text().trimmed(),flow->isChecked(),!warnings->isChecked()};QString base=parent->text().trimmed();if(!QDir::isAbsolutePath(base))throw std::runtime_error("Choose an absolute downloads folder.");job=QDir(base).filePath("download-"+QUuid::createUuid().toString(QUuid::WithoutBraces));auto args=r.arguments(job);program=command->text().trimmed();if(program.isEmpty())throw std::runtime_error("Select the installed ohqbuild executable.");if(!QDir().mkpath(job))throw std::runtime_error("Cannot create the download workspace.");frozen=args;QSettings s;s.setValue("gistoohq/executable",program);s.setValue("gistoohq/downloadFolder",base);launch();}catch(const std::exception& e){status->setText(QString::fromUtf8(e.what()));}});
  connect(resume,&QPushButton::clicked,this,[this]{if(!frozen.isEmpty()&&process.state()==QProcess::NotRunning)launch();});connect(cancel,&QPushButton::clicked,this,[this]{stop();});
  connect(use,&QPushButton::clicked,this,[this]{try{selectDownloadedWatershedPackage(window,QDir(job).filePath("hydropinn"),warnings->isChecked());status->setText("Validated package selected in the Data tab. Review the model and split before training.");}catch(const std::exception& e){status->setText(QString::fromUtf8(e.what()));use->setEnabled(false);}});
  connect(check,&QPushButton::clicked,this,[this]{if(process.state()!=QProcess::NotRunning)return;++generation;checking=true;running(true);process.start(command->text().trimmed(),{"data","run","--help"});timeout.start(15000);});
  connect(browse,&QPushButton::clicked,this,[this]{auto p=QFileDialog::getExistingDirectory(this,"Downloads folder",parent->text());if(!p.isEmpty())parent->setText(p);});
  connect(qApp,&QCoreApplication::aboutToQuit,&process,[this]{if(process.state()!=QProcess::NotRunning){process.kill();process.waitForFinished(2000);}});
 }
};
}
void validateDownloadedWatershedPackage(const QString& directory,bool allowWarnings){(void)reviewedNativePackage(directory,allowWarnings);}
void selectDownloadedWatershedPackage(QMainWindow& window,const QString& directory,bool allowWarnings){
 auto manifest=reviewedNativePackage(directory,allowWarnings);
 auto* path=window.findChild<QLineEdit*>("HydroPackagePathEdit");auto* source=window.findChild<QComboBox*>("HydroDataSourceCombo");auto* profile=window.findChild<QComboBox*>("HydroPackageProfileCombo");auto* id=window.findChild<QLineEdit*>("HydroCatchmentIdEdit");
 if(!path||!source||!profile||!id)throw std::runtime_error("The application's package controls are unavailable.");
 path->setText(QFileInfo(directory).absoluteFilePath());profile->setCurrentText("rainfall-runoff");id->setText(manifest.value("site_id").toString());source->setCurrentText("Hydro Package");
}
void installWatershedDataWorkflow(QMainWindow& window){auto* menu=window.menuBar()->addMenu("Data");auto* action=menu->addAction("Get watershed data…");action->setObjectName("GetWatershedDataAction");QObject::connect(action,&QAction::triggered,&window,[&window]{if(auto* existing=window.findChild<QDialog*>("WatershedDataDialog")){existing->show();existing->raise();existing->activateWindow();return;}auto* dialog=new DownloadDialog(window);dialog->setAttribute(Qt::WA_DeleteOnClose);dialog->show();});}
