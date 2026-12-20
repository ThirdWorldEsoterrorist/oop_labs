# python setup.py build_ext --inplace
from setuptools import setup
from Cython.Build import cythonize
import numpy as np

setup(
    name="pathfinder",
    ext_modules=cythonize(
        "pathfinder.pyx",
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
    include_dirs=[np.get_include()],
    # Явно указываю MinGW, у меня он не видел
    options={
        "build_ext": {
            "compiler": "mingw32",
        }
    },
)
