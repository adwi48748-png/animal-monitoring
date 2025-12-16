#!/bin/bash
echo "=== Memperbarui dependencies untuk Python 3.12 ==="

# Uninstall versi lama
pip uninstall -y ultralytics torch torchvision

# Install versi yang kompatibel dengan Python 3.12
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu

# Install ultralytics versi terbaru yang kompatibel
pip install ultralytics==8.3.1

# Install dependencies lain
pip install opencv-python==4.9.0.80
pip install Flask==3.0.2
pip install mysql-connector-python==8.2.0
pip install scikit-learn==1.5.0
pip install numpy==1.26.4
pip install Pillow==10.2.0
pip install joblib==1.3.2

echo "=== Instalasi selesai ==="