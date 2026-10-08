#!/usr/bin/env bash
# Run after every container start: apt packages live outside /home/jovyan and are lost on restart.
set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq \
  libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev libglew-dev libosmesa6-dev \
  libexpat1 libfontconfig1-dev libmagickwand-dev \
  tmux git-lfs
