# Build the C++ exposure engine as a Python module:
#     pip install pybind11
#     python setup.py build_ext --inplace
# This creates cvaengine.*.so (Mac/Linux) or cvaengine.*.pyd (Windows) in this folder.
import sys
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

opt = ["/O2"] if sys.platform == "win32" else ["-O3"]

ext = Pybind11Extension(
    "cvaengine",
    ["cpp/bindings.cpp"],
    include_dirs=["cpp"],
    cxx_std=17,
    extra_compile_args=opt,
)

setup(name="cvaengine", ext_modules=[ext], cmdclass={"build_ext": build_ext})
