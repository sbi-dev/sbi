# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from sbi.__version__ import __version__  # noqa: F401

# isort: off
from torch.distributions import Distribution as _Distribution

# zuko switches off the argument validation of all PyTorch distributions when it is
# imported. sbi works with and without it, so it restores what the user had.
_validate_args = _Distribution._validate_args
import zuko as _zuko  # noqa: E402, F401

_Distribution._validate_args = _validate_args
del _Distribution, _validate_args, _zuko
# isort: on
