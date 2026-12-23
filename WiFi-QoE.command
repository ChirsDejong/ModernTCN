#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  print -u2 '请先按 wifi_qoe/LAUNCH.md 创建项目 Python 环境。'
  exit 1
fi
exec .venv/bin/python -u -m wifi_qoe.live "$@"
