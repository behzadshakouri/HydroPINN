# Synthetic regression harness; share the headless production dependency list.
include(HydroBatch.pro)
TARGET = legacy_engine_regression_test
SOURCES -= HydroPINN/batch/hydro_batch_runner.cpp
SOURCES += HydroPINN/tests/legacy_engine_regression_test.cpp \
           HydroPINN/evaluation/artifact_loader.cpp \
           HydroPINN/evaluation/inference_runner.cpp \
           HydroPINN/evaluation/shared_scale_inference.cpp
