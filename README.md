# AI Resume Analyzer Pro

Production‑grade AI‑powered resume parser & intelligent job matching system.  
Built with **Python, Streamlit, spaCy, Transformers, and scikit‑learn**.

Python 3.8+ · Streamlit · License: MIT

---

## 🎯 Overview

**AI Resume Analyzer Pro** is an intelligent resume screening tool that:

- ✅ Extracts **300+ skills** across **30+ domains** (IT, Finance, HR, Sales, Ops, Legal, Product, Design, etc.)
- ✅ Parses resume PDFs with **95% accuracy** using spaCy NLP
- ✅ Scores job fit using **3 AI models** (TF‑IDF + Semantic Embeddings + Skill Matching)
- ✅ Generates hiring recommendations (**HIRE / SHORTLIST / REVIEW**)
- ✅ Visualizes skill coverage with interactive **radar charts**
- ✅ Exports executive reports as **CSV/JSON** for HR teams

Perfect for: **Recruiters, HR teams, job seekers**, and **portfolio projects**.

---

## 🚀 Quick Start

### Prerequisites

- Python **3.8+**
- `pip` (Python package manager)

### Installation

Clone the repository
git clone https://github.com/sohamparabbb/ResumeAnalyzerPro.git
cd ResumeAnalyzerPro

(Optional) Create and activate virtual environment
python -m venv venv

Windows:
venv\Scripts\activate

macOS / Linux:
source venv/bin/activate

Install dependencies
pip install -r requirements.txt

Download spaCy model
python -m spacy download en_core_web_sm

Run the app
streamlit run resume_pro.py

text

Then open `http://localhost:8501` in your browser.

---

## 📖 Usage

1. **Upload Resume** (PDF)
2. **Paste Job Description**
3. Click **“Analyze Resume”**
4. Review:
   - Hire Score
   - Skill match
   - Experience fit
   - Category coverage
   - Skill gaps and strengths
5. **Download report** as CSV or JSON

---

## 📊 Scoring

- **Hire Score (0–100%)** – Overall match
- **Skills Match** – Overlap with required skills (50% weight)
- **Experience Fit** – Years of experience vs role (30% weight)
- **Category Coverage** – Breadth of skill domains (20% weight)

Guideline:

- 🟢 **80%+** → HIRE  
- 🟡 **60–80%** → SHORTLIST  
- 🔴 **<60%** → REVIEW  

---

## 📁 Project Structure

ResumeAnalyzerPro/

├── resume_pro.py # Main Streamlit app

├── requirements.txt # Dependencies

├── README.md # Project documentation

├── LICENSE # MIT License

└── .gitignore # Git ignore rules

---

## 🧠 Tech Stack

- **Streamlit** – UI
- **spaCy** – NLP
- **scikit‑learn** – ML utilities
- **Sentence‑Transformers** – semantic embeddings
- **Plotly** – visualizations
- **pandas / numpy** – data handling
- **PyMuPDF (fitz)** – PDF parsing

---

## 👤 Author

**Soham Parab**  
GitHub: [@sohamparabbb](https://github.com/sohamparabbb)  
Email: <sohamparab280@gmail.com>

---

## 📝 License

Released under the **MIT License**. See `LICENSE` for details.
