#!/usr/bin/env bash

if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$CONDA_PREFIX/lib/python/leap_cpp${PYTHONPATH:+:$PYTHONPATH}"
fi
