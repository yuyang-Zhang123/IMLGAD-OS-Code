@echo off
setlocal
cd /d "%~dp0\.."
set PYTHONUNBUFFERED=1
conda run -n IMLGAD-OS --no-capture-output python scripts/run_paper_explain_experiments.py --datasets mutag,weibo --device cpu %*
