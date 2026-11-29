"""OpenMP settings for the environment threads. Call configure_threads() before importing torch."""
import importlib.util
import os
import pathlib
import sys


def configure_threads(module_name):
    """Bind the environment threads of raisimGymTorch.env.bin.<module_name> to cores where that helps.

    A module built with GCC shares PyTorch's OpenMP runtime (libgomp), and binding its threads to
    cores makes them step faster. A module built with Clang uses LLVM's runtime (libomp) beside
    PyTorch's libgomp, which binds the main thread to one core when OMP_PROC_BIND is set; libomp
    would then run every environment thread on that core, so its threads stay unbound. Unbound
    libomp threads step as fast, since VectorizedEnvironment keeps them awake between steps.
    """
    if sys.platform.startswith('linux'):
        spec = importlib.util.find_spec('raisimGymTorch.env.bin.' + module_name)
        if spec is not None and b'libomp.so' in pathlib.Path(spec.origin).read_bytes():
            print(f'[RAISIM_GYM] {module_name} uses libomp beside torch\'s libgomp: its threads are not bound to cores')
        else:
            os.environ.setdefault('OMP_PROC_BIND', 'close')
            os.environ.setdefault('OMP_PLACES', 'cores')
    os.environ.setdefault('OMP_DYNAMIC', 'FALSE')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
