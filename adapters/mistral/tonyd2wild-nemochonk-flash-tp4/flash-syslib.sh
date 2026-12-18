#!/bin/sh
# The libraries cv2 (opencv-python, which mistral_common uses for image input) needs and the NGC image lacks, as the
# kit's README section 3, step 5 adds them to syslib/: copied from the omni image, found the way the README lists them
# (ldd over the cv2 shared objects, "not found").
#   collect DEST            in the omni stage: copy every library the cv2 shared objects resolve to into DEST
#   place CLOSURE SYSLIB    in the NGC stage: copy from CLOSURE into SYSLIB each library ldd reports missing for cv2
#                           or for a file already in SYSLIB (libroce_1shot_verbs.so included), until none is missing
set -eu
site=/usr/local/lib/python3.12/dist-packages

case "${1:-}" in
collect)
  dest=$2
  mkdir -p "$dest"
  find "$site/cv2" -name '*.so*' -type f | while read -r lib; do
    ldd "$lib" | awk '$2 == "=>" && $3 ~ /^\// {print $3}'
  done | sort -u | while read -r dep; do
    cp -L "$dep" "$dest/$(basename "$dep")"
  done
  ;;
place)
  closure=$2 syslib=$3
  # scripts/flash_node.sh LD_LIBRARY_PATH (CUDA_COMPAT=0)
  ldpath=/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.0/lib64:/usr/local/nvidia/lib:$syslib
  missing() {
    find "$site/cv2" "$syslib" -name '*.so*' -type f | while read -r lib; do
      LD_LIBRARY_PATH=$ldpath ldd "$lib" | awk '$2 == "=>" && $3 == "not" {print $1}'
    done | sort -u
  }
  passes=0
  while names=$(missing) && [ -n "$names" ]; do
    passes=$((passes + 1))
    if [ "$passes" -gt 5 ]; then
      echo "flash-syslib: still missing after 5 passes: $names" >&2
      exit 1
    fi
    for name in $names; do
      if [ ! -f "$closure/$name" ]; then
        echo "flash-syslib: $name is missing and the omni image's cv2 closure does not have it" >&2
        exit 1
      fi
      cp "$closure/$name" "$syslib/$name"
      echo "flash-syslib: $name"
    done
  done
  ;;
*)
  echo "usage: flash-syslib.sh collect DEST | place CLOSURE SYSLIB" >&2
  exit 2
  ;;
esac
