#!/usr/bin/env bash
# Construit llama-server comme la build Qwen4 du boîtier (RTX 3090 + RTX 3060, CUDA 8.6).
# Options : celles de la build de prod lisible (/home/claude/llama-qwen4-mix/build/CMakeCache.txt,
# relue le 22/12) et de build-base.sh, cité par le rendu de la build #33562 du 20/12 :
# Release, CUDA pour sm_86, nvcc de /usr/local/cuda, sans curl, tests compilés.
# Le CMakeCache des builds en service (/home/snotra/...) n'est pas lisible par le compte claude :
# l'égalité de leurs options n'est pas vérifiée.
# Usage, depuis la racine du dépôt : snotra/build.sh [dossier de build, défaut build]
# Variables : JOBS (défaut 6). La build tourne en nice 19 : les cartes servent la prod.
set -euo pipefail
BUILD_DIR="${1:-build}"
JOBS="${JOBS:-6}"
cd "$(git rev-parse --show-toplevel)"
nice -n 19 cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=ON
nice -n 19 cmake --build "$BUILD_DIR" -j "$JOBS" \
  --target llama-server test-server-component test-server-prompt-cache test-arg-parser
"$BUILD_DIR/bin/llama-server" --version
