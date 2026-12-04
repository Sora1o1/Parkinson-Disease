@echo off
echo ================================================================================
echo FINAL EXECUTION - RUN VALIDATION AND PUSH TO GITHUB
echo ================================================================================
echo.
echo This will:
echo   1. Run corrected validation notebook (generates honest ~82%% metrics)
echo   2. Commit the results
echo   3. Push everything to GitHub
echo.
echo Your GitHub repo: https://github.com/Sora1o1/Parkinson-Disease
echo ================================================================================
echo.
pause

echo.
echo ================================================================================
echo [STEP 1/3] RUNNING CORRECTED VALIDATION NOTEBOOK
echo ================================================================================
echo.
echo Installing required packages...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn jupyter nbconvert

echo.
echo Executing notebook (this takes 5-10 minutes)...
echo.
python run_corrected_validation.py

if %errorlevel% neq 0 (
    echo.
    echo ERROR: Notebook execution failed!
    echo Please check the error messages above.
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo [STEP 2/3] COMMITTING RESULTS
echo ================================================================================
echo.
git add 02_CORRECTED_Proper_Validation.ipynb corrected_validation_results.csv corrected_validation_summary.txt
git commit -m "Results: Add executed corrected validation with honest metrics"

if %errorlevel% neq 0 (
    echo Note: Nothing new to commit (this is OK if notebook already has results)
)

echo.
echo ================================================================================
echo [STEP 3/3] PUSHING TO GITHUB
echo ================================================================================
echo.
echo Pushing to: https://github.com/Sora1o1/Parkinson-Disease
echo.
git push origin main

if %errorlevel% neq 0 (
    echo.
    echo ERROR: Push failed!
    echo.
    echo Possible reasons:
    echo   - Not authenticated with GitHub
    echo   - No internet connection
    echo.
    echo To authenticate: gh auth login
    echo.
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo SUCCESS! PROJECT PUSHED TO GITHUB
echo ================================================================================
echo.
echo GitHub repository: https://github.com/Sora1o1/Parkinson-Disease
echo.
echo ================================================================================
echo DISPLAYING RESULTS
echo ================================================================================
echo.

if exist corrected_validation_summary.txt (
    type corrected_validation_summary.txt
) else (
    echo Note: Summary file not found
)

echo.
echo ================================================================================
echo NEXT STEPS FOR YOUR CV
echo ================================================================================
echo.
echo 1. Check your GitHub repo:
echo    https://github.com/Sora1o1/Parkinson-Disease
echo.
echo 2. Update your CV with the CORRECTED section from CV_ENTRY.md
echo    Use the EXACT F1-Score from the results above!
echo.
echo 3. Review interview talking points in:
echo    - CV_ENTRY.md
echo    - FIXES_COMPLETED.md
echo    - URGENT_FIXES.md
echo.
echo 4. Key talking point:
echo    "I identified data leakage from subject overlap and corrected it using
echo     GroupKFold validation. The honest result is 82%%, which demonstrates
echo     proper validation methodology."
echo.
echo ================================================================================
echo REPOSITORY READY FOR BOLOGNA UNIVERSITY APPLICATION
echo ================================================================================
echo.
pause
