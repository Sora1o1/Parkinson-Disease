@echo off
echo ================================================================================
echo PARKINSON'S PROJECT - EXECUTE NEXT STEPS
echo ================================================================================
echo.
echo This script will:
echo   1. Install/verify required packages
echo   2. Run the corrected validation notebook
echo   3. Display the honest results
echo   4. Guide you through GitHub setup
echo.
echo Expected time: 10-15 minutes
echo ================================================================================
echo.
pause

echo.
echo [STEP 1/4] Checking Python installation...
echo --------------------------------------------------------------------------------
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found!
    echo Please install Python 3.8+ from python.org
    pause
    exit /b 1
)
echo OK - Python found
echo.

echo [STEP 2/4] Installing/verifying required packages...
echo --------------------------------------------------------------------------------
echo This may take a few minutes if packages need to be downloaded...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn jupyter nbconvert

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)
echo OK - All packages installed
echo.

echo [STEP 3/4] Running corrected validation notebook...
echo --------------------------------------------------------------------------------
echo This will take 5-10 minutes to complete...
echo Please wait...
echo.
python run_corrected_validation.py

if %errorlevel% neq 0 (
    echo ERROR: Notebook execution failed
    echo Please check the error messages above
    pause
    exit /b 1
)
echo.
echo OK - Notebook executed successfully
echo.

echo [STEP 4/4] Displaying results...
echo --------------------------------------------------------------------------------
echo.
if exist corrected_validation_summary.txt (
    type corrected_validation_summary.txt
) else (
    echo WARNING: Summary file not found
    echo Please check if notebook executed correctly
)
echo.

echo ================================================================================
echo CORRECTED VALIDATION COMPLETE!
echo ================================================================================
echo.
echo Files created:
echo   - corrected_validation_results.csv
echo   - corrected_validation_summary.txt
echo   - 02_CORRECTED_Proper_Validation.ipynb (executed with results)
echo.
echo ================================================================================
echo NEXT STEPS - GITHUB SETUP
echo ================================================================================
echo.
echo Please follow the instructions in GITHUB_SETUP_GUIDE.md
echo.
echo Quick start:
echo   1. Create repo on GitHub: https://github.com/new
echo      Name: parkinsons-disease-prediction
echo      Visibility: Public
echo      Do NOT initialize with README
echo.
echo   2. Connect your local repo (replace YOUR_USERNAME):
echo      git remote add origin https://github.com/YOUR_USERNAME/parkinsons-disease-prediction.git
echo.
echo   3. Push to GitHub:
echo      git push -u origin main
echo.
echo   4. Update your CV with the CORRECTED section from CV_ENTRY.md
echo.
echo Full instructions: See GITHUB_SETUP_GUIDE.md
echo ================================================================================
echo.
pause
