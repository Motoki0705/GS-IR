from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="gs-ir-renderutils",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "renderutils_plugin",
            [
                "c_src/mesh.cu",
                "c_src/loss.cu",
                "c_src/bsdf.cu",
                "c_src/normal.cu",
                "c_src/cubemap.cu",
                "c_src/common.cpp",
                "c_src/torch_bindings.cpp",
            ],
            extra_compile_args={"cxx": ["-DNVDR_TORCH"], "nvcc": ["-DNVDR_TORCH"]},
            libraries=["cuda", "nvrtc"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
