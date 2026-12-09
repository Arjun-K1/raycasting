@echo off
REM Build Raycasting.exe on Windows. Run this in the folder with raycasting.py.
REM Needs Python on PATH.
pip install numpy scikit-image imageio matplotlib pyinstaller
pyinstaller --onefile --name Raycasting raycasting.py
echo Done. The exe is at dist\Raycasting.exe
