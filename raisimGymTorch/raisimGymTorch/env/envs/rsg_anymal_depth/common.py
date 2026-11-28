"""What runner.py, student.py and check.py share: the configuration, environments and the teacher."""
import copy
import importlib.util
import io
import os
import pathlib
import sys

if sys.platform.startswith('linux'):
    # Environment threads bound to cores step faster. A module built against LLVM's OpenMP (libomp,
    # Clang) runs beside torch's libgomp, which binds the main thread to one core first; libomp would
    # then bind every environment thread to that core, so they stay unbound.
    module = importlib.util.find_spec('raisimGymTorch.env.bin.rsg_anymal_depth')
    if module is not None and b'libomp.so' in pathlib.Path(module.origin).read_bytes():
        print('[RAISIM_GYM] rsg_anymal_depth uses libomp beside torch\'s libgomp: its threads are not bound to cores')
    else:
        os.environ.setdefault('OMP_PROC_BIND', 'close')
        os.environ.setdefault('OMP_PLACES', 'cores')
os.environ.setdefault('OMP_DYNAMIC', 'FALSE')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import torch
import torch.nn as nn
from ruamel.yaml import YAML

import raisimGymTorch.algo.ppo.module as ppo_module
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
from raisimGymTorch.env.bin import rsg_anymal_depth

TASK_PATH = os.path.dirname(os.path.realpath(__file__))
HOME_PATH = os.path.realpath(TASK_PATH + '/../../../../..')
DATA_PATH = HOME_PATH + '/raisimGymTorch/data'
SAVED_FILES = [TASK_PATH + '/' + name for name in ('cfg.yaml', 'Environment.hpp', 'common.py')]
PROPRIO_DIM = 48  # the observation entries that the student sees too

cfg = YAML().load(open(TASK_PATH + '/cfg.yaml'))
TERRAIN_TYPES = list(cfg['environment']['terrain']['types'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def activation():
    return nn.ELU(inplace=True)


def make_env(changes=None, seed=cfg['seed']):
    """Environments as cfg.yaml configures them, with `changes` applied: {'terrain/curriculum': False}
    sets cfg['environment']['terrain']['curriculum']."""
    config = copy.deepcopy(cfg['environment'])
    for key, value in (changes or {}).items():
        *path, last = key.split('/')
        node = config
        for part in path:
            node = node[part]
        node[last] = value
    stream = io.StringIO()
    YAML().dump(config, stream)
    env = VecEnv(rsg_anymal_depth.RaisimGymEnv(HOME_PATH + '/rsc', stream.getvalue()))
    env.seed(seed)
    return env


def iteration(checkpoint_path):
    """N of a checkpoint named <name>_N.pt."""
    return int(os.path.basename(checkpoint_path).split('_')[1].split('.')[0])


def load_teacher(path, env):
    """The teacher's policy from runner.py's full_N.pt; env takes the teacher's observation scaling."""
    checkpoint = torch.load(path, map_location=device)
    network = ppo_module.MLP(list(checkpoint.get('policy_net', cfg['teacher']['policy_net'])), activation,
                             env.num_obs, env.num_acts)
    network.load_state_dict(checkpoint['actor_architecture_state_dict'])
    env.load_scaling(os.path.dirname(path), iteration(path))
    return network.architecture.to(device).eval()
