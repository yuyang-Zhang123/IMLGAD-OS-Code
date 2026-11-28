@echo off
setlocal
cd /d "%~dp0\.."
python scripts\run_mutag_explain.py --trial 0 --num-explanations 3 --device cpu %*
