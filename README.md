# HydroPINN

Standalone Qt/LibTorch hydrology application and headless batch runner, extracted from PyTorchCPP. GIStoOHQ remains a separate data acquisition/package producer.

## Build

Clone with `git clone --recurse-submodules https://github.com/behzadshakouri/HydroPINN.git`. For an existing checkout run `git submodule update --init --recursive`. Utilities is pinned to its upstream revision and retains its own Apache2.0 license.

Linux prerequisites: C++17 compiler, Qt5 Core/Gui/Widgets/Charts development tools and qmake, LibTorch (matching C++ ABI), Armadillo, OpenMP, OpenSSL and Python3. Keep LibTorch outside this repository.

```sh
mkdir build
cd build
qmake ../HydroPINN.pro LIBTORCH_PATH=/path/to/libtorch TORCH_CXX11_ABI=1
make -j2
./HydroPINN
```

For the headless runner use a separate build directory and `qmake ../HydroBatch.pro LIBTORCH_PATH=/path/to/libtorch TORCH_CXX11_ABI=1`. The two Python source generators run during qmake. No sibling PyTorchCPP checkout is required.

## Documentation and tests

- [Application workflow](Hydro/README.md)
- [Dataset contract](Hydro/DATASET_CONTRACT.md)
- [Model semantics](Hydro/APPROACHES.md)
- [Repository extraction](docs/REPOSITORY_SPLIT.md)

Run the lightweight scientific check with `bash Hydro/tests/run_scientific_core_test.sh`. Further synthetic tests and their build scripts are in `Hydro/tests/`. Historical experiment scripts are retained for provenance; scripts referring to author-local data paths are not a portable dataset distribution or permission to rerun closed studies.

Model scores depend on task, data, split, support and seed. Physical context or a residual correction does not by itself establish conservation, classical PINN constraints or improved skill.

## License

The upstream GNU AGPL version3 license is retained verbatim in [LICENSE.md](LICENSE.md). Existing author attribution and scoped Git history are preserved.
