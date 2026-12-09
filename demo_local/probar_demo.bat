@echo off
rem Doble clic: demo de la practica 4 (ofensivo / no ofensivo). No necesita TensorFlow.
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"
python -c "import emoji, h5py, sklearn, scipy, pandas, joblib" 2> nul || (
  echo Instalando paquetes ligeros: emoji, h5py, scikit-learn, scipy, pandas...
  python -m pip install --user -q emoji h5py scikit-learn scipy pandas joblib
)
if not exist "modelo\red_simple.keras" (
  echo Falta la carpeta modelo: baja MyDrive/p4_ofensivo/modelo de Google Drive y ponla junto a este archivo.
  pause
  exit /b
)
echo Cargando la red...
python demo.py
pause
