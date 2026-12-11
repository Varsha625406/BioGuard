# build_exe.ps1
Write-Host "Installing PyInstaller..."
pip install pyinstaller

Write-Host "Building Executable for BioGuard Desktop App (main.py)..."
# Adding best.pt to the build (Using directory mode for instant startup instead of onefile)
pyinstaller --name BioGuard --onedir --add-data "best.pt;." main.py

Write-Host "Build Complete! Check the 'dist' folder for BioGuard.exe"
