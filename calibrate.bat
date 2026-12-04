@echo off
chcp 65001 >nul
cd /d "%~dp0"
python cube_pose.py --recalibrate
pause
