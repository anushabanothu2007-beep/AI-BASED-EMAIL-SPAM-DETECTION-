# AI-Based Email Spam Detection

A beginner-friendly Streamlit prototype that classifies pasted email text as **Spam** or **Not Spam** using TF-IDF and Multinomial Naive Bayes.

## Run in VS Code

1. Install Python 3.11+ and VS Code with the Python extension.
2. Open this folder in VS Code.
3. Open **Terminal → New Terminal**.
4. (Optional) Create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
5. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
6. Start the app:
   ```powershell
   python -m streamlit run app.py
   ```
7. Open the local address shown in the terminal, usually `http://localhost:8501`.

If PowerShell blocks virtual-environment activation, skip activation and run the install and Streamlit commands with `python -m` as shown.

## How it works

- The app uses a small built-in labelled teaching dataset.
- `TfidfVectorizer` converts email text into numerical features.
- `MultinomialNB` learns patterns from the sample messages and predicts a class.
- Streamlit displays the result and model probability.

## Important limitations

This is a demonstration prototype, not a production email security product. The training dataset is small and hand-written, so predictions and confidence can be unreliable. For a serious project, train and evaluate on a large, representative, labelled public email dataset using separate training and test sets. Report precision, recall, F1-score, and a confusion matrix. The app does not connect to an inbox, scan attachments, validate URLs, or automatically move messages.
