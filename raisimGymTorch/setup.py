import os
import sys
import subprocess
import platform
import sysconfig
import re

from setuptools import Extension, find_packages
from setuptools.command.build_ext import build_ext
from setuptools.command.develop import develop
from distutils.core import setup

__CMAKE_PREFIX_PATH__ = None
__DEBUG__ = False


def read_raisim_version():
    env_version = os.environ.get("RAISIM_VERSION")
    if env_version:
        return env_version

    root_cmake = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "CMakeLists.txt"))
    with open(root_cmake, "r", encoding="utf-8") as f:
        contents = f.read()

    for pattern in (
        r"project\(\s*raisim\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)",
        r"set\(\s*RAISIM_VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)",
    ):
        match = re.search(pattern, contents)
        if match:
            return match.group(1)

    raise RuntimeError(f"Could not parse RAISIM_VERSION from {root_cmake}")


if "--CMAKE_PREFIX_PATH" in sys.argv:
    index = sys.argv.index('--CMAKE_PREFIX_PATH')
    __CMAKE_PREFIX_PATH__ = sys.argv[index+1]
    sys.argv.remove("--CMAKE_PREFIX_PATH")
    sys.argv.remove(__CMAKE_PREFIX_PATH__)

if "--Debug" in sys.argv:
    index = sys.argv.index('--Debug')
    sys.argv.remove("--Debug")
    __DEBUG__ = True


class CMakeDevelop(develop):
    """Install editable using the PyTorch from the selected environment."""

    def run(self):
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            os.path.dirname(os.path.abspath(__file__)),
            "--use-pep517",
            "--no-build-isolation",
        ]
        if self.install_dir:
            command.extend(("--target", self.install_dir))
        if self.no_deps:
            command.append("--no-deps")
        if self.user:
            command.append("--user")
        if self.prefix:
            command.extend(("--prefix", self.prefix))
        if self.index_url:
            command.extend(("--index-url", self.index_url))
        subprocess.check_call(command)


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=''):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def run(self):
        try:
            out = subprocess.check_output(['cmake', '--version'])
        except OSError:
            raise RuntimeError("CMake must be installed to build the following extensions: " +
                               ", ".join(e.name for e in self.extensions))

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        python_exec = sys.executable
        python_include = sysconfig.get_paths().get("include")
        python_prefix = sysconfig.get_config_var("prefix") or sys.prefix

        cmake_args = ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=' + extdir,
                      '-DPYTHON_EXECUTABLE=' + python_exec,
                      '-DPython_EXECUTABLE=' + python_exec,
                      '-DPython_ROOT_DIR=' + python_prefix,
                      '-DRAISIMGYM_TORCH_WITH_LIBTORCH=ON']
        if python_include:
            cmake_args.append('-DPython_INCLUDE_DIR=' + python_include)
            cmake_args.append('-DPython_INCLUDE_DIRS=' + python_include)

        if __CMAKE_PREFIX_PATH__ is not None:
            cmake_args.append('-DCMAKE_PREFIX_PATH=' + __CMAKE_PREFIX_PATH__)
        # Build against other RaiSim / rayrai installations, e.g. a development install.
        for root in ('RAISIMGYM_RAISIM_ROOT', 'RAISIMGYM_RAYRAI_ROOT'):
            if os.environ.get(root):
                cmake_args.append('-D{}={}'.format(root, os.path.abspath(os.environ[root])))
        cfg = 'Debug' if __DEBUG__ else 'Release'
        build_args = ['--config', cfg]

        if platform.system() == "Windows":
            cmake_args += ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{}={}'.format(cfg.upper(), extdir)]
            if sys.maxsize > 2**32:
                cmake_args += ['-A', 'x64']
            build_args += ['--', '/m']
        else:
            cmake_args += ['-DCMAKE_BUILD_TYPE=' + cfg]
            build_args += ['--', '-j2']

        env = os.environ.copy()
        include_flag = f"-I{python_include}" if python_include else ""
        cxxflags = env.get('CXXFLAGS', '')
        env['CXXFLAGS'] = f"{cxxflags} {include_flag} -DVERSION_INFO=\\\"{self.distribution.get_version()}\\\"".strip()
        if not os.path.exists(self.build_temp):
            os.makedirs(self.build_temp)
        subprocess.check_call(['cmake', ext.sourcedir] + cmake_args, cwd=self.build_temp, env=env)
        subprocess.check_call(['cmake', '--build', '.'] + build_args, cwd=self.build_temp)

setup(
    name='raisim_gym_torch',
    version=read_raisim_version(),
    author='Jemin Hwangbo',
    license="proprietary",
    packages=find_packages(),
    author_email='jemin.hwangbo@gmail.com',
    description='gym for raisim using torch.',
    long_description='',
    ext_modules=[CMakeExtension('_raisim_gym')],
    cmdclass=dict(build_ext=CMakeBuild, develop=CMakeDevelop),
    include_package_data=True,
    zip_safe=False,
)
