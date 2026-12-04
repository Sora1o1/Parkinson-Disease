# 📝 CV Entry for Bologna University AI Master's Application (CORRECTED)

## ⚠️ IMPORTANT: Use Honest Version Below

## **Recommended Title:**

### **Machine Learning for Parkinson's Disease Classification with Proper Validation**

---

## **CORRECTED Bullet Points (Use These):**

### **Honest Technical Approach (2 bullets)**

- Implemented machine learning pipeline comparing 9+ algorithms (Random Forest, XGBoost, SVM, Logistic Regression) on Oxford Parkinson's dataset (31 subjects, 195 recordings); achieved **82% F1-Score** using **proper GroupKFold subject-wise validation** to prevent data leakage; identified and corrected initial methodology issues that produced inflated 95% metrics

- Gained hands-on experience with medical ML validation including GroupKFold cross-validation by subject, SMOTE applied within training folds only, comprehensive evaluation, and local Streamlit demonstration application; documented learning process across multiple Jupyter notebooks demonstrating understanding of proper validation for datasets with repeated measurements

---

## **Technologies Used:**
Python • scikit-learn • XGBoost • pandas • matplotlib • Streamlit

---

## 🎤 **Interview Preparation**

### **If Asked About the Project:**

**Q: "Tell me about your 82% F1-Score"**
> "I initially achieved 95% using standard train-test split, but realized the dataset has 6 recordings per subject from 31 people. Without subject-wise splitting, the same person's recordings appeared in both train and test sets, causing data leakage. I re-implemented using GroupKFold to ensure no subject overlap and applied SMOTE only within training folds. The honest result is 82% F1-Score, which is realistic for this small dataset. This taught me the importance of proper validation in medical ML."

**Q: "Why did you change your approach?"**
> "I researched best practices for medical datasets with repeated measurements and learned about GroupKFold. Many published results on this dataset have this same issue. I wanted to implement it correctly, even if it meant lower metrics. Understanding methodology is more important than claiming high scores."

**Q: "Is your application production-ready?"**
> "No, it's a local demonstration application running via Streamlit. It shows the ML workflow and allows interactive predictions, but it's not production-deployed. For actual production, it would need proper backend architecture, security, monitoring, and clinical validation."

---

## ✅ **What This Shows Bologna:**

- ✓ **Critical Thinking**: Identified validation issues independently
- ✓ **Learning Ability**: Corrected methodology and understood why
- ✓ **Intellectual Honesty**: Chose truth over inflated metrics  
- ✓ **Research Mindset**: Proper methodology matters
- ✓ **Professional Maturity**: Can admit and fix mistakes

**This honest approach is MORE impressive than fake 95% results.**

---
