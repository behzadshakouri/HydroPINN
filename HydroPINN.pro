# ============================================================
# HydroPINN.pro
# Separate Qt GUI project for hydrology / physics-informed ML.
# This keeps the existing GUI app/project files untouched.
# ============================================================

QT += core gui widgets charts

CONFIG += c++17 console
CONFIG -= app_bundle
TEMPLATE = app
TARGET = HydroPINN

# =========================
# Host profile
# =========================
# Pick ONE profile, or pass one from qmake:
#   qmake HydroPINN.pro CONFIG+=PowerEdge
# =========================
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
message("HydroPINN build commit=$$GIT_COMMIT")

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
    error("LibTorch not found. Run qmake with LIBTORCH_PATH=/path/to/libtorch or install it in /mnt/3rd900/Projects/libtorch, /usr/local/libtorch, or /opt/libtorch.")
}

message("Using LIBTORCH_PATH=$$LIBTORCH_PATH")

INCLUDEPATH += \
    $$LIBTORCH_PATH/include/torch/csrc/api/include \
    $$LIBTORCH_PATH/include \
    . Utilities HydroPINN HydroPINN/dataset HydroPINN/models HydroPINN/physics

LIBS += -L$$LIBTORCH_PATH/lib -ltorch -ltorch_cpu -lc10
LIBS += -lgomp -lpthread -larmadillo -lcrypto
QMAKE_CXXFLAGS += -fopenmp
QMAKE_LFLAGS += -fopenmp

isEmpty(TORCH_CXX11_ABI) { TORCH_CXX11_ABI = 1 }
QMAKE_CXXFLAGS += -D_GLIBCXX_USE_CXX11_ABI=$$TORCH_CXX11_ABI
message("Using TORCH_CXX11_ABI=$$TORCH_CXX11_ABI")

unix:!macx { QMAKE_LFLAGS += -Wl,-rpath,$$LIBTORCH_PATH/lib }
CONFIG(release, debug|release) { QMAKE_CXXFLAGS += -O3 } else { QMAKE_CXXFLAGS += -O0 -g }

GISTOHQ_PINN_WINDOW = $$PWD/HydroPINN/generated/hydropinnwindow_gistohq_pinn.cpp
GISTOHQ_PINN_GENERATOR = $$PWD/HydroPINN/generate_gistohq_pinn_window.py
system(python3 $$system_quote($$GISTOHQ_PINN_GENERATOR))
!exists($$GISTOHQ_PINN_WINDOW) {
    error("Failed to generate GIStoOHQ PINN-enabled HydroPINN window source.")
}

REDUCED_RESERVOIR_GENERATOR = $$PWD/HydroPINN/generate_reduced_reservoir_supervised_wrappers.py
GENERATED_FFN_WRAPPER = $$PWD/HydroPINN/generated/ffn_wrapper_reduced_reservoir.cpp
GENERATED_LSTM_NETWORK_WRAPPER = $$PWD/HydroPINN/generated/lstmnetworkwrapper_reduced_reservoir.cpp
system(python3 $$system_quote($$REDUCED_RESERVOIR_GENERATOR))
!exists($$GENERATED_FFN_WRAPPER) { error("Failed to generate reduced-reservoir FFN wrapper.") }
!exists($$GENERATED_LSTM_NETWORK_WRAPPER) { error("Failed to generate reduced-reservoir LSTM wrapper.") }

SOURCES += \
    HydroPINN/main_hydropinn.cpp \
    HydroPINN/watershed_data_dialog.cpp \
    $$GISTOHQ_PINN_WINDOW \
    HydroPINN/input_output_plot.cpp \
    HydroPINN/sweep_manager.cpp \
    HydroPINN/quick_sweep.cpp \
    HydroPINN/full_tuning_pipeline.cpp \
    HydroPINN/goal_batch_actions.cpp \
    HydroPINN/forecast_dialog.cpp \
    HydroPINN/method_results_dialog.cpp \
    HydroPINN/models/daily_methods_facade.cpp \
    HydroPINN/prediction_mode_actions.cpp \
    HydroPINN/prediction_mode_dialog.cpp \
    HydroPINN/ui_cleanup.cpp \
    HydroPINN/batch_results_summary.cpp \
    HydroPINN/batch_results_auto_view.cpp \
    HydroPINN/build_identity_ui.cpp \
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
    HydroPINN/evaluation/artifact_loader.cpp \
    HydroPINN/evaluation/inference_runner.cpp \
    HydroPINN/evaluation/shared_scale_inference.cpp \
    HydroPINN/models/pinn_wrapper.cpp \
    HydroPINN/physics/physics_config.cpp \
    HydroPINN/physics/rr_physics.cpp \
    $$GENERATED_FFN_WRAPPER \
    HydroPINN/models/ffn_pinn_wrapper.cpp \
    HydroPINN/models/lstm_wrapper.cpp \
    HydroPINN/models/lstm_pinn_wrapper.cpp \
    $$GENERATED_LSTM_NETWORK_WRAPPER

HEADERS += \
    HydroPINN/forecast_dialog.h \
    HydroPINN/models/hourly_package_check.h \
    HydroPINN/method_results_dialog.h \
    HydroPINN/models/method_ranking.h \
    HydroPINN/models/method_comparison_cohort.h \
    HydroPINN/models/daily_csv_check.h \
    HydroPINN/prediction_mode_dialog.h \
    HydroPINN/models/prediction_mode.h \
    HydroPINN/models/daily_kernel_model.h \
    HydroPINN/models/daily_five_methods.h \
    HydroPINN/models/daily_methods_facade.h \
    HydroPINN/models/daily_simulation_run.h \
    neuralnetworkwrapper.h neuralnetworkfactory.h commontypes.h Normalization.h TestHyperParameters.h \
    ga.h ga.hpp hyperparameters.h individual.h \
    Utilities/TimeSeries.h Utilities/TimeSeries.hpp Utilities/TimeSeriesSet.h Utilities/TimeSeriesSet.hpp \
    Utilities/Distribution.h Utilities/Matrix.h Utilities/Matrix_arma.h Utilities/Matrix_arma_sp.h \
    Utilities/QuickSort.h Utilities/Utilities.h Utilities/Vector.h Utilities/Vector_arma.h \
    HydroPINN/hydropinnwindow.h HydroPINN/batch_results_summary.h HydroPINN/build_identity.h \
    HydroPINN/dataset/ddrr_loader.h HydroPINN/dataset/gistohq_hourly_harmonizer.h \
    HydroPINN/dataset/gistohq_package_adapter.h HydroPINN/dataset/gistohq_model_rows.h \
    HydroPINN/dataset/gistohq_tensor_builder.h HydroPINN/dataset/gistohq_temporal_csv.h \
    HydroPINN/dataset/hydro_checksum.h HydroPINN/dataset/hydro_dataset_contract.h \
    HydroPINN/dataset/hydro_package_directory.h HydroPINN/dataset/hydro_units.h HydroPINN/dataset/forecast_alignment.h \
    HydroPINN/dataset/hydro_tensor_builder.h HydroPINN/dataset/csv_tensor_builder.h HydroPINN/dataset/reservoir_physics_tensor_builder.h \
    HydroPINN/dataset/lag_builder.h HydroPINN/dataset/lagged_tensor_builder.h \
    HydroPINN/dataset/sequence_builder.h HydroPINN/dataset/chronological_split.h HydroPINN/dataset/tensor_scaler.h \
    HydroPINN/evaluation/hydro_metrics.h HydroPINN/evaluation/experiment_exporter.h HydroPINN/evaluation/experiment_loader.h \
    HydroPINN/evaluation/artifact_loader.h HydroPINN/evaluation/inference_runner.h HydroPINN/evaluation/model_checkpoint.h \
    HydroPINN/evaluation/shared_scale_inference.h \
    HydroPINN/physics/physics_config.h HydroPINN/physics/rr_physics.h \
    HydroPINN/models/hydro_run_types.h HydroPINN/models/hydro_lstm_module.h \
    HydroPINN/models/physics_batch.h HydroPINN/models/reservoir_routing_tensor.h \
    HydroPINN/models/ffn_wrapper.h HydroPINN/models/ffn_pinn_wrapper.h HydroPINN/models/ffn_reservoir_pinn_wrapper.h HydroPINN/models/ffn_two_reservoir_pinn_wrapper.h HydroPINN/models/pinn_wrapper.h \
    HydroPINN/models/lstm_wrapper.h HydroPINN/models/lstm_pinn_wrapper.h HydroPINN/models/lstmnetworkwrapper.h

qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target

HEADERS += HydroPINN/watershed_data_dialog.h HydroPINN/watershed_data_request.h
