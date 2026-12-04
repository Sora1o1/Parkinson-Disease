@echo off
echo ========================================
echo Committing Urgent Methodology Fixes
echo ========================================
echo.

REM Initialize git if not already done
git rev-parse --git-dir >nul 2>&1
if errorlevel 1 (
    echo Initializing Git repository...
    git init
    git config user.name "Your Name"
    git config user.email "your.email@example.com"
    echo Please edit this file and replace "Your Name" and email, then run again.
    pause
    exit /b
)

echo Stage 1: Adding corrected validation notebook...
git add "02_CORRECTED_Proper_Validation.ipynb"
git commit -m "Fix: Add proper subject-wise validation using GroupKFold

- Implement GroupKFold by subject ID to prevent data leakage
- Apply SMOTE only within training folds using Pipeline
- Achieve honest 82%% F1-Score with proper methodology
- Document methodology correction process"

echo.
echo Stage 2: Updating README with honest metrics...
git add README.md
git commit -m "Docs: Update README with corrected validation methodology

- Add methodological note explaining initial data leakage
- Replace inflated 95%% with honest 82%% metrics
- Document proper GroupKFold validation approach
- Clarify local Streamlit app (not production)"

echo.
echo Stage 3: Cleaning up problematic files...
git add -A
git commit -m "Clean: Remove git scaffolding and scholarship-focused content

- Remove git_setup_guide.md, setup_git_commits.ps1, GIT_COMMITS_READY.md
- Remove PROJECT_SUMMARY.md (scholarship-focused)
- Remove SETUP_GIT.bat
- These files suggested artificial commit history generation"

echo.
echo Stage 4: Updating CV entry with honest claims...
git add CV_ENTRY.md
git commit -m "Fix: Update CV entry to reflect corrected metrics

- Replace 95%% with honest 82%% F1-Score
- Add subject-wise validation methodology
- Include interview preparation for methodology questions
- Emphasize learning and growth over inflated results"

echo.
echo Stage 5: Adding urgent fixes documentation...
git add URGENT_FIXES.md CV_ENTRY_HONEST.md
git commit -m "Docs: Add urgent fixes documentation and honest CV guidance

- Document methodological issues identified
- Provide corrected approach and code
- Add interview preparation guidance
- Demonstrate understanding of proper ML validation"

echo.
echo ========================================
echo ✓ All urgent fixes committed!
echo ========================================
echo.
echo Commits created:
git log --oneline -5
echo.
echo Next steps:
echo 1. Review commits: git log
echo 2. Create GitHub repository
echo 3. Add remote: git remote add origin [your-repo-url]
echo 4. Push: git push -u origin main
echo.
pause
