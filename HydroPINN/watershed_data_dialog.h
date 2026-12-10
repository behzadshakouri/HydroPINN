#pragma once
#include <QString>
class QMainWindow;
void validateDownloadedWatershedPackage(const QString& directory, bool allowWarnings = false);
// Selects a QC-reviewed GIStoOHQ export without starting any training.
void selectDownloadedWatershedPackage(QMainWindow& window, const QString& directory, bool allowWarnings = false);
void installWatershedDataWorkflow(QMainWindow& window);
