//! Pinned PyPI wheels providing ONNX Runtime and CUDA libraries (checksums as published by PyPI).
//! Wheels are zip archives; only their shared libraries are extracted, no Python is used.

use crate::models::ModelSpec;

pub const RUNTIME_WHEELS: &[ModelSpec] = &[
    ModelSpec {
        key: "onnxruntime_gpu",
        filename: "onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        purpose: "ONNX Runtime (CUDA build) for GPU effects",
        size_mb: 239.8,
        optional: false,
        expected_sha256: Some("09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36"),
    },
    ModelSpec {
        key: "nvidia_cuda_runtime",
        filename: "nvidia_cuda_runtime-13.5.37-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/0b/7c/14b8f5518f8951e9dca57ea80f44f8ea8bcc8671812e6cc38009f3205e57/nvidia_cuda_runtime-13.5.37-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        purpose: "CUDA runtime",
        size_mb: 2.4,
        optional: false,
        expected_sha256: Some("df2b79a8852f10d1fef8c848489c49eebb5754051bf870202a862831412b179d"),
    },
    ModelSpec {
        key: "nvidia_nvjitlink",
        filename: "nvidia_nvjitlink-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/cc/1f/2321702b8d60b4b4dd18b957f61612dbac9cb1c07e940cf6582106b7c8b8/nvidia_nvjitlink-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        purpose: "CUDA JIT linker",
        size_mb: 44.5,
        optional: false,
        expected_sha256: Some("280d7cb9649704145f074b8dbde500de04ce02d0872e066e20a83c17bcaa93eb"),
    },
    ModelSpec {
        key: "nvidia_cublas",
        filename: "nvidia_cublas-13.10.1.6-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/27/11/db2c1a4321c2145928f87e0f647104d3a908f78d4d582908759ce81a0c17/nvidia_cublas-13.10.1.6-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
        purpose: "CUDA BLAS",
        size_mb: 423.7,
        optional: false,
        expected_sha256: Some("0f26cf49a81377fd96f519e28fd56c5f638a2581f303d531f60e633fb222e1ea"),
    },
    ModelSpec {
        key: "nvidia_cufft",
        filename: "nvidia_cufft-12.5.0.14-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/c6/8f/f909edaadf9a7acf1b92f805a384b6984193bd595b45005f8e320d4170cf/nvidia_cufft-12.5.0.14-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        purpose: "CUDA FFT",
        size_mb: 157.4,
        optional: false,
        expected_sha256: Some("b8be26837a5abad2b5b74f3e92dd29f622a42934b355be0961a48712cbba23ad"),
    },
    ModelSpec {
        key: "nvidia_curand",
        filename: "nvidia_curand-10.4.5.25-py3-none-manylinux_2_27_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/12/63/636e5dc9afb2959bfc0042a357d5567358df829b66c96d9fc36d77dc0596/nvidia_curand-10.4.5.25-py3-none-manylinux_2_27_x86_64.whl",
        purpose: "CUDA random",
        size_mb: 73.5,
        optional: false,
        expected_sha256: Some("22bb226a857e5888fe6b54ae465fc4371296bcff13a35f79e19691bcf454f529"),
    },
    ModelSpec {
        key: "nvidia_nvrtc",
        filename: "nvidia_cuda_nvrtc-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/a9/54/db4e7f650746265f61c05cf1f8f556dd8c6739b58c823fbc9a7d6fda3247/nvidia_cuda_nvrtc-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        purpose: "CUDA runtime compiler",
        size_mb: 55.5,
        optional: false,
        expected_sha256: Some("86b4d68058807988b7d9af5b44917a0601e9c337f35ccd657bfb3c759ff8d8bc"),
    },
    ModelSpec {
        key: "nvidia_cudnn",
        filename: "nvidia_cudnn_cu13-9.28.1.4-py3-none-manylinux_2_27_x86_64.whl",
        url: "https://files.pythonhosted.org/packages/ef/6f/94535c450d44a68ef0b43d7a5e54c0e5ecda2ca3db7daec5d54c8d94e0d8/nvidia_cudnn_cu13-9.28.1.4-py3-none-manylinux_2_27_x86_64.whl",
        purpose: "cuDNN",
        size_mb: 492.9,
        optional: false,
        expected_sha256: Some("a54f205b1db1f2895d99f398754db1369816f0569dd459731f925635cf7b65ec"),
    },
];
