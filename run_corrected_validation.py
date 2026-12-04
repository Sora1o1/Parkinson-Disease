"""
Run the corrected validation notebook and generate honest results
"""
import subprocess
import sys
import os

print("=" * 80)
print("RUNNING CORRECTED VALIDATION NOTEBOOK")
print("=" * 80)
print()
print("This will:")
print("  1. Execute 02_CORRECTED_Proper_Validation.ipynb")
print("  2. Generate honest metrics using GroupKFold by subject")
print("  3. Create result files (CSV and TXT)")
print()
print("Expected time: 5-10 minutes")
print("=" * 80)
print()

# Check if jupyter is installed
try:
    result = subprocess.run(['jupyter', '--version'], 
                          capture_output=True, text=True, check=True)
    print("✓ Jupyter found:", result.stdout.strip())
except (subprocess.CalledProcessError, FileNotFoundError):
    print("❌ Jupyter not found. Installing...")
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'jupyter'], check=True)
    print("✓ Jupyter installed")

print()
print("Starting notebook execution...")
print("-" * 80)

try:
    # Execute the notebook
    cmd = [
        'jupyter', 'nbconvert',
        '--to', 'notebook',
        '--execute',
        '--inplace',
        '02_CORRECTED_Proper_Validation.ipynb',
        '--ExecutePreprocessor.timeout=600'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    
    print("✓ Notebook executed successfully!")
    print()
    print("=" * 80)
    print("RESULTS GENERATED")
    print("=" * 80)
    print()
    print("Files created:")
    print("  • corrected_validation_results.csv")
    print("  • corrected_validation_summary.txt")
    print()
    
    # Display the summary if it exists
    if os.path.exists('corrected_validation_summary.txt'):
        print("Summary:")
        print("-" * 80)
        with open('corrected_validation_summary.txt', 'r') as f:
            print(f.read())
    
    print()
    print("=" * 80)
    print("✓ CORRECTED VALIDATION COMPLETE")
    print("=" * 80)
    print()
    print("Next steps:")
    print("  1. Review the results in corrected_validation_summary.txt")
    print("  2. Push to GitHub (see instructions below)")
    print("  3. Update your CV with the honest metrics")
    
except subprocess.CalledProcessError as e:
    print("❌ Error executing notebook:")
    print(e.stderr)
    sys.exit(1)
