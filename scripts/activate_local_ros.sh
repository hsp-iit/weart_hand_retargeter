#!/usr/bin/env bash
# A relocated RoboStack environment may retain the original machine's prefix
# in setup.sh. Re-source ROS with the actual Pixi prefix, then put this
# environment's Python and libraries first, even in an already sourced shell.
export AMENT_CURRENT_PREFIX="$CONDA_PREFIX"
export AMENT_PYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python"
. "$CONDA_PREFIX/local_setup.sh"

export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
_weart_python_site="$("$CONDA_PREFIX/bin/python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$_weart_python_site:$CONDA_PREFIX/lib/python/site-packages${PYTHONPATH:+:$PYTHONPATH}"
unset _weart_python_site
