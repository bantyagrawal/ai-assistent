@echo off
title Rebuilding Portable Release (AppLocker-Safe)
cd /d "%~dp0"
echo --------------------------------------------------
echo   Generating Portable Release Folder in dist/...
echo --------------------------------------------------
python build_portable.py
echo --------------------------------------------------
echo   Build Completed!
echo   Output folder: dist\AI_Interview_Assistant
echo --------------------------------------------------
pause
