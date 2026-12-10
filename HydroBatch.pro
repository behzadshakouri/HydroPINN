# Headless HydroPINN experiment batch runner.
QT += core
CONFIG += c++17 console
CONFIG -= app_bundle
TEMPLATE = app
TARGET = HydroBatch

isEmpty(HOST_PROFILE) {
    CONFIG += Jason
    DEFINES += Jason
}
contains(CONFIG, Jason) { DEFINES += Jason }
contains(CONFIG, Behzad) { DEFINES += Behzad }
contains(CONFIG, PowerEdge) { DEFINES += PowerEdge }
contains(CONFIG, Arash) { DEFINES += Arash }
contains(CONFIG, SligoCreek) { DEFINES += SligoCreek }

DEFINES += DEBUG_ TORCH_SUPPORT _arma ARMA_USE_OPENMP QT_NO_KEYWORDS

# Embed the source revision used by this binary. __DATE__/__TIME__ are captured
# by HydroPINN/build_identity.h during compilation.
GIT_COMMIT = $$system(git -C $$system_quote($$PWD) rev-parse --short HEAD 2>/dev/null)
isEmpty(GIT_COMMIT) { GIT_COMMIT = unknown }
DEFINES += HYDRO_GIT_COMMIT=\"$$GIT_COMMIT\"
message("HydroBatch build commit=$$GIT_COMMIT")

isEmpty(LIBTORCH_PATH) {
    contains(DEFINES, Jason) { LIBTORCH_PATH = /usr/local/libtorch }
    contains(DEFINES, Arash) { LIBTORCH_PATH = /usr/local/libtorch }
    contains(DEFINES, PowerEdge) { LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch }
    contains(DEFINES, Behzad) { LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch }
}
!exists($$LIBTORCH_PATH/include/torch/csrc/api/include/torch/torch.h) {
    exists(/mnt/3rd900/Projects/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch
    } else: exists(/usr/local/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /usr/local/libtorch
    } else: exists(/opt/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /opt/libtorch
    }
}
!exists($$LIBTORCH_PATH/include/torch/csrc/api/include/torch/torch.h) {
    error("LibTorch not found. Set LIBTORCH_PATH or install it in a supported location.")
}

INCLUDEPATH += \
    $$LIBTORCH_PATH/include/torch/csrc/api/include \
    $$LIBTORCH_PATH/include \
    . Utilities HydroPINN HydroPINN/dataset HydroPINN/models HydroPINN/physics HydroPINN/evaluation

LIBS += -L$$LIBTORCH_PATH/lib -ltorch -ltorch_cpu -lc10
LIBS += -lgomp -lpthread -larmadillo -lcrypto
QMAKE_CXXFLAGS += -fopenmp
QMAKE_LFLAGS += -fopenmp

isEmpty(TORCH_CXX11_ABI) { TORCH_CXX11_ABI = 1 }
QMAKE_CXXFLAGS += -D_GLIBCXX_USE_CXX11_ABI=$$TORCH_CXX11_ABI
unix:!macx { QMAKE_LFLAGS += -Wl,-rpath,$$LIBTORCH_PATH/lib }

CONFIG(release, debug|release) { QMAKE_CXXFLAGS += -O3 } else { QMAKE_CXXFLAGS += -O0 -g }

REDUCED_RESERVOIR_GENERATOR = $$PWD/HydroPINN/generate_reduced_reservoir_supervised_wrappers.py
GENERATED_FFN_WRAPPER = $$PWD/HydroPINN/generated/ffn_wrapper_reduced_reservoir.cpp
GENERATED_LSTM_NETWORK_WRAPPER = $$PWD/HydroPINN/generated/lstmnetworkwrapper_reduced_reservoir.cpp
system(python3 $$system_quote($$REDUCED_RESERVOIR_GENERATOR))
!exists($$GENERATED_FFN_WRAPPER) { error("Failed to generate reduced-reservoir FFN wrapper.") }
!exists($$GENERATED_LSTM_NETWORK_WRAPPER) { error("Failed to generate reduced-reservoir LSTM wrapper.") }

SOURCES += \
    HydroPINN/batch/hydro_batch_runner.cpp \
    HydroPINN/build_identity_batch.cpp \
    neuralnetworkwrapper.cpp \
    neuralnetworkfactory.cpp \
    hyperparameters.cpp \
    Utilities/Distribution.cpp \
    Utilities/Matrix.cpp \
    Utilities/Matrix_arma.cpp \
    Utilities/Matrix_arma_sp.cpp \
    Utilities/QuickSort.cpp \
    Utilities/Utilities.cpp \
    Utilities/Vector.cpp \
    Utilities/Vector_arma.cpp \
    HydroPINN/dataset/ddrr_loader.cpp \
    HydroPINN/dataset/gistohq_hourly_harmonizer.cpp \
    HydroPINN/dataset/gistohq_package_adapter.cpp \
    HydroPINN/dataset/gistohq_model_rows.cpp \
    HydroPINN/dataset/gistohq_temporal_csv.cpp \
    HydroPINN/dataset/hydro_checksum.cpp \
    HydroPINN/dataset/hydro_dataset_contract.cpp \
    HydroPINN/dataset/lag_builder.cpp \
    HydroPINN/dataset/sequence_builder.cpp \
    HydroPINN/evaluation/experiment_exporter.cpp \
    HydroPINN/evaluation/experiment_loader.cpp \
    HydroPINN/models/pinn_wrapper.cpp \
    HydroPINN/physics/physics_config.cpp \
    HydroPINN/physics/rr_physics.cpp \
    $$GENERATED_FFN_WRAPPER \
    HydroPINN/models/ffn_pinn_wrapper.cpp \
    HydroPINN/models/lstm_wrapper.cpp \
    HydroPINN/models/lstm_pinn_wrapper.cpp \
    HydroPINN/models/lstm_regional_pretrain.cpp \
    HydroPINN/models/ffn_hydrofusion_wrapper.cpp \
    HydroPINN/models/hydrofusion_forecast_wrapper.cpp \
    $$GENERATED_LSTM_NETWORK_WRAPPER

HEADERS += \
    neuralnetworkwrapper.h neuralnetworkfactory.h commontypes.h Normalization.h TestHyperParameters.h \
    ga.h ga.hpp hyperparameters.h individual.h \
    Utilities/TimeSeries.h Utilities/TimeSeries.hpp Utilities/TimeSeriesSet.h Utilities/TimeSeriesSet.hpp \
    Utilities/Distribution.h Utilities/Matrix.h Utilities/Matrix_arma.h Utilities/Matrix_arma_sp.h \
    Utilities/QuickSort.h Utilities/Utilities.h Utilities/Vector.h Utilities/Vector_arma.h \
    HydroPINN/build_identity.h \
    HydroPINN/dataset/ddrr_loader.h HydroPINN/dataset/gistohq_hourly_harmonizer.h \
    HydroPINN/dataset/gistohq_package_adapter.h HydroPINN/dataset/gistohq_model_rows.h \
    HydroPINN/dataset/gistohq_tensor_builder.h HydroPINN/dataset/gistohq_temporal_csv.h \
    HydroPINN/dataset/hydro_checksum.h HydroPINN/dataset/hydro_dataset_contract.h \
    HydroPINN/dataset/hydro_package_directory.h HydroPINN/dataset/hydro_units.h HydroPINN/dataset/forecast_alignment.h \
    HydroPINN/dataset/hydro_tensor_builder.h HydroPINN/dataset/csv_tensor_builder.h HydroPINN/dataset/reservoir_physics_tensor_builder.h \
    HydroPINN/dataset/lag_builder.h HydroPINN/dataset/lagged_tensor_builder.h \
    HydroPINN/dataset/sequence_builder.h HydroPINN/dataset/chronological_split.h HydroPINN/dataset/tensor_scaler.h \
    HydroPINN/dataset/resolve_test_end_x.h HydroPINN/dataset/resolve_test_end_x_tensor.h \
    HydroPINN/dataset/lstm_sequence_builder.h HydroPINN/dataset/multi_basin_sampling.h HydroPINN/dataset/basin_runoff_depth.h \
    HydroPINN/evaluation/hydro_metrics.h HydroPINN/evaluation/experiment_exporter.h HydroPINN/evaluation/experiment_loader.h \
    HydroPINN/physics/physics_config.h HydroPINN/physics/rr_physics.h \
    HydroPINN/models/hydro_run_types.h HydroPINN/models/hydro_lstm_module.h \
    HydroPINN/models/physics_batch.h HydroPINN/models/reservoir_routing_tensor.h \
    HydroPINN/models/ffn_wrapper.h HydroPINN/models/ffn_pinn_wrapper.h HydroPINN/models/ffn_reservoir_pinn_wrapper.h HydroPINN/models/ffn_two_reservoir_pinn_wrapper.h HydroPINN/models/pinn_wrapper.h \
    HydroPINN/models/lstm_wrapper.h HydroPINN/models/lstm_pinn_wrapper.h HydroPINN/models/lstmnetworkwrapper.h \
    HydroPINN/models/lstm_regional_pretrain.h \
    HydroPINN/models/ffn_hydrofusion_wrapper.h \
    HydroPINN/experiments/gistohq_sligo/hydrofusion_feature_builder.h \
    HydroPINN/experiments/gistohq_sligo/hydrofusion_log_residual.h \
    HydroPINN/experiments/gistohq_sligo/hydrofusion_synthetic_fixture.h \
    HydroPINN/experiments/gistohq_sligo/hydrofusion_dataset_assembly.h \
    HydroPINN/experiments/gistohq_sligo/hydrofusion_metadata_sidecar.h