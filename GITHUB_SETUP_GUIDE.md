# GitHub Setup Guide - Parkinson's Disease Project

## 🎯 Goal
Push your corrected, interview-ready project to GitHub for Bologna University AI Master's application.

---

## Step 1: Run the Corrected Validation

Execute the corrected notebook to generate honest results:

```powershell
python run_corrected_validation.py
```

**Expected output:**
- F1-Score: ~82-85% (honest metric)
- Files created: `corrected_validation_results.csv`, `corrected_validation_summary.txt`
- Time: 5-10 minutes

---

## Step 2: Create GitHub Repository

### Option A: Using GitHub Website (Recommended)

1. Go to https://github.com/new
2. Repository name: `parkinsons-disease-prediction`
3. Description: `Parkinson's Disease detection using voice biomarkers with proper GroupKFold validation`
4. Visibility: **Public**
5. ❌ **Do NOT** initialize with README (we already have one)
6. Click **Create repository**

### Option B: Using GitHub CLI

```powershell
gh repo create parkinsons-disease-prediction --public --source=. --remote=origin --push
```

---

## Step 3: Connect Local Repository to GitHub

After creating the repo on GitHub, copy the repository URL (should look like `https://github.com/YOUR_USERNAME/parkinsons-disease-prediction.git`)

Then run:

```powershell
# Add the remote
git remote add origin https://github.com/YOUR_USERNAME/parkinsons-disease-prediction.git

# Verify it was added
git remote -v
```

---

## Step 4: Push Your Code

```powershell
# Push all commits to GitHub
git push -u origin main
```

If you get an error about "main" not existing, try:

```powershell
# Check your branch name
git branch

# If it's "master", rename it to "main"
git branch -M main

# Then push
git push -u origin main
```

---

## Step 5: Verify on GitHub

1. Go to your repository: `https://github.com/YOUR_USERNAME/parkinsons-disease-prediction`
2. Check that you see:
   - ✓ README.md with honest 82% metrics
   - ✓ 5 commits visible
   - ✓ All code files present
   - ✓ Corrected validation notebook
   - ❌ NO git scaffolding files (deleted)
   - ❌ NO scholarship language

---

## Step 6: Update Your CV

Use the **CORRECTED** section from `CV_ENTRY.md`:

```
Parkinson's Disease Prediction | Machine Learning | Python

• Developed voice biomarker classifier for Parkinson's detection (Oxford dataset, 31 subjects, 195 recordings)
• Achieved 82% F1-Score using Random Forest with proper GroupKFold validation; identified and corrected initial data leakage from subject overlap in train-test splits
• Built end-to-end pipeline: EDA, feature engineering, model comparison (RF, XGBoost, SVM), Streamlit deployment

GitHub: https://github.com/YOUR_USERNAME/parkinsons-disease-prediction
```

**Critical:** The 82% must match the actual result from your notebook!

---

## Step 7: Prepare for Interview

Review these files:
- `CV_ENTRY.md` - talking points about the corrections
- `FIXES_COMPLETED.md` - complete documentation
- `URGENT_FIXES.md` - what was wrong and why

**Key talking points:**
1. "I initially got ~95% but realized I had data leakage from subject overlap"
2. "I corrected it using GroupKFold to ensure no subject appears in both train and test"
3. "The honest result is 82%, which is realistic for a small medical dataset"
4. "This experience taught me the importance of proper validation in medical ML"

---

## Troubleshooting

### "Permission denied" error
You need to authenticate with GitHub:
```powershell
gh auth login
```

### "Branch 'main' doesn't exist"
Your default branch might be 'master':
```powershell
git branch -M main
git push -u origin main
```

### "Repository not found"
Check that you've created the repo on GitHub and used the correct URL:
```powershell
git remote -v
```

---

## Final Checklist

Before submitting to Bologna:

- [ ] Ran corrected notebook and got ~82-85% F1-Score
- [ ] Pushed all 5 commits to GitHub
- [ ] README shows honest 82% metrics
- [ ] No git scaffolding files in repo
- [ ] CV matches GitHub metrics exactly
- [ ] Can explain the data leakage issue and correction
- [ ] Repository URL added to CV

---

## Next: Fix Other Projects

The reviewer also flagged:
1. **Credit Card Fraud** - feature engineering issues
2. **Toxic Comment Classifier** - needs review

Apply similar honesty fixes to those projects.

---

**Remember:** An honest 82% with proper methodology impresses Bologna's committee more than a fake 95% that you can't defend in an interview.
