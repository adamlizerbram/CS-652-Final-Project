#!/usr/bin/env bash
# System packages for MuJoCo rendering (Debian/Ubuntu). In a container that resets on restart, rerun after each start.
set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq \
  libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev libglew-dev libosmesa6-dev \
  libexpat1 libfontconfig1-dev libmagickwand-dev \
  tmux git-lfs
