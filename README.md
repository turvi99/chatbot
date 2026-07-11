<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/NLTK-NLP-4EA94B?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Tkinter-GUI-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Tests-41%20Passed-brightgreen?style=for-the-badge&logo=pytest&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
</p>

<h1 align="center">🏥 MedBot v2.0 — AI-Powered Healthcare Chatbot</h1>

<p align="center">
  <strong>An intelligent, NLP-driven medical assistant that classifies symptoms, detects emergencies in real-time, and provides preliminary health guidance — built with a deep learning pipeline and a fully-featured desktop GUI.</strong>
</p>

<p align="center">
  <em>Academic Project — Software Engineering &amp; Project Management</em><br/>
  <em>Team: Samarth Kumar Pal · Rakesh Kumar · Amber Kakkar · Akash Upadhyay</em>
</p>

---

## 📌 Table of Contents

- [Highlights](#-highlights)
- [Diseases Covered](#-diseases-covered-9)
- [System Architecture](#-system-architecture)
- [NLP & ML Pipeline](#-nlp--ml-pipeline)
- [Features](#-features)
- [Screenshots & UML Diagrams](#-uml-diagrams)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Testing](#-testing)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Key Design Decisions](#-key-design-decisions)
- [Disclaimer](#%EF%B8%8F-disclaimer)
- [License](#-license)

---

## ✨ Highlights

| Metric | Value |
|:--|:--|
| **Diseases Covered** | 9 (including 4 new in v2.0) |
| **Intent Categories** | 25 intents with symptoms, prevention, medicines & diet |
| **Model Architecture** | 3-layer Dense Neural Network (128 → 64 → softmax) |
| **Test Coverage** | 41 unit tests across 5 test classes |
| **Emergency Response** | Real-time keyword detection with popup alerts |
| **GUI Themes** | 5 customizable color themes + 5 font options |

---

## 🩺 Diseases Covered (9)

<table>
<tr>
<td>

**Original (v1.0)**
- 🤧 Common Cold
- 🌡️ Fever
- 🩸 Diabetes
- 🧠 Depression
- 🫁 Asthma

</td>
<td>

**New in v2.0**
- 🦠 COVID-19
- ❤️‍🩹 Hypertension
- 🦟 Malaria
- 💔 Heart Disease

</td>
</tr>
</table>

Each disease includes:
- **Symptom recognition** — natural language patterns mapped to disease intents
- **Medicine suggestions** — OTC and prescription medications
- **Prevention methods** — lifestyle and hygiene recommendations
- **Dietary guidance** — foods and nutrients to support recovery

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    MedBot v2.0 System                    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   ┌───────────┐    ┌──────────────────┐                │
│   │   User     │───▶│  ChatInterface   │                │
│   │  (Input)   │    │   (Tkinter GUI)  │                │
│   └───────────┘    └────────┬─────────┘                │
│                             │                           │
│              ┌──────────────┼──────────────┐            │
│              ▼              ▼              ▼            │
│   ┌──────────────┐ ┌──────────────┐ ┌─────────────┐   │
│   │  Emergency   │ │   Chatbot    │ │    BMI      │   │
│   │  Detector    │ │   Engine     │ │  Calculator │   │
│   │ (Keyword)    │ │  (NLP + DL)  │ │  (Popup)    │   │
│   └──────────────┘ └──────┬───────┘ └─────────────┘   │
│                            │                            │
│              ┌─────────────┼─────────────┐              │
│              ▼             ▼             ▼              │
│   ┌──────────────┐ ┌────────────┐ ┌───────────────┐   │
│   │  Tokenizer   │ │ Bag-of-    │ │  Keras Model  │   │
│   │  Lemmatizer  │ │ Words      │ │  (.h5 file)   │   │
│   │  (NLTK)      │ │ Encoder    │ │  128→64→out   │   │
│   └──────────────┘ └────────────┘ └───────────────┘   │
│                                          │              │
│                                          ▼              │
│                                  ┌──────────────┐      │
│                                  │ intents.json │      │
│                                  │ (25 intents) │      │
│                                  └──────────────┘      │
└─────────────────────────────────────────────────────────┘
```

---

## 🧠 NLP & ML Pipeline

### Training Phase (`training_py.py`)

```
intents.json ──▶ Tokenize ──▶ Lemmatize ──▶ Build Vocabulary ──▶ Bag-of-Words ──▶ Train NN ──▶ chatbotmodel.h5
                  (NLTK)       (WordNet)      (words.pkl)         (Binary BoW)     (Keras)      (Saved Model)
```

### Inference Phase (`gui.py` / `chatbot_py.py`)

```
User Message ──▶ Tokenize ──▶ Lemmatize ──▶ Bag-of-Words ──▶ model.predict() ──▶ Filter (≥0.25) ──▶ Response
                                              (Binary BoW)      (Softmax)          (Threshold)
```

### Model Architecture

| Layer | Type | Neurons | Activation | Regularization |
|:------|:-----|:--------|:-----------|:---------------|
| 1 | Dense | 128 | ReLU | Dropout (50%) |
| 2 | Dense | 64 | ReLU | Dropout (50%) |
| 3 (Output) | Dense | *num_classes* | Softmax | — |

- **Optimizer**: SGD (lr=0.01, momentum=0.9, Nesterov accelerated)
- **Loss Function**: Categorical Cross-Entropy
- **Training**: 200 epochs, batch size 5
- **Confidence Threshold**: 0.25 (filters low-confidence predictions)

---

## 🚀 Features

### 🔴 Emergency Detection System
Real-time keyword scanning **before** ML inference — detects 12 emergency phrases including:
> `chest pain` · `heart attack` · `can't breathe` · `unconscious` · `stroke` · `dying` · `not breathing`

Triggers an **immediate popup alert** with emergency contacts:
- 🇮🇳 India: **108** (Ambulance)
- 🇺🇸 USA: **911**
- 🇬🇧 UK: **999**

### 🧮 BMI Calculator
Built-in BMI tool (Tools → BMI Calculator) with color-coded categories:
- 🔵 Underweight (< 18.5) · 🟢 Normal (18.5–24.99) · 🟠 Overweight (25–29.99) · 🔴 Obese (≥ 30)

### 💾 Save Chat Logs
Export conversations as timestamped `.txt` files via File → Save Chat Log

### 🎨 5 Theme Presets
| Theme | Background | Text |
|:------|:-----------|:-----|
| Default | Light Grey | Black |
| Grey | Dark Grey | White |
| Dark Blue | Navy | White |
| Turquoise | Teal | White |
| Hacker | Black | Green |

### 🔤 5 Font Options
Default/Verdana · Times · System · Helvetica · Fixedsys

### 🩺 Doctor Consultation Links
Connects users to online doctors via 1mg, Tata Health, and DocOnline

### 🛡️ Graceful Degradation
If the model file is missing, the app still launches and prompts users to train the model first

---

## 📐 UML Diagrams

The project includes **3 professional UML diagrams** (`UML_Diagrams.html` — open in browser):

### 1. Use Case Diagram
9 use cases with actors (Patient, Online Doctor), including `«include»` and `«extend»` relationships — e.g., *Enter Symptoms* `«include»` → *Classify Intent (Neural Net)*, *Get Disease Info* `«extend»` → *Emergency Alert*

### 2. Class Diagram
6 classes with full attribute/method signatures:
`ChatInterface` · `ChatbotEngine` · `BMICalculator` · `IntentDatabase` · `TrainingModule` · `EmergencyDetector`

### 3. Sequence Diagram
12-step interaction flow from user input → emergency check → NLP tokenization → model prediction → intent matching → response display

---

## 🛠️ Tech Stack

| Category | Technology |
|:---------|:-----------|
| **Language** | Python 3.8+ |
| **Deep Learning** | TensorFlow / Keras |
| **NLP** | NLTK (Tokenization, WordNet Lemmatization) |
| **GUI Framework** | Tkinter |
| **Data Processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Testing** | pytest (parametrized, fixtures) |
| **Model Format** | HDF5 (`.h5`) |
| **Serialization** | pickle, JSON |

---

## 📁 Project Structure

```
chatbot/
├── medbot_enhanced/
│   ├── gui.py                     # 🖥️  Main application — Tkinter GUI (run this)
│   ├── chatbot_py.py              # 🤖  NLP chatbot engine (CLI version)
│   ├── training_py.py             # 🧠  Model training script (run once)
│   ├── test_chatbot.py            # ✅  41 unit tests (pytest)
│   ├── intents.json               # 📋  Intent dataset — 25 intents, 9 diseases
│   ├── chatbotmodel.h5            # 💾  Trained Keras model (155 KB)
│   ├── words.pkl                  # 📦  Vocabulary (serialized)
│   ├── classes.pkl                # 📦  Intent classes (serialized)
│   ├── heart-disease.csv          # 📊  Cleveland Heart Disease dataset (303 rows)
│   ├── Data_Analysis.ipynb        # 📈  Exploratory Data Analysis notebook
│   ├── chat.txt                   # 💬  Sample conversation log
│   ├── LICENSE                    # ⚖️   MIT License
│   └── README.md                  # 📖  Project README (inner)
│
├── Project_Plan_MedBot_v2.docx    # 📅  Project Plan + Gantt Chart
├── SRS_MedBot_v2.docx             # 📝  Software Requirements Specification
├── UML_Diagrams.html              # 📐  Use Case, Class & Sequence Diagrams
└── README.md                      # 📖  This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/turvi99/chatbot.git
cd chatbot/medbot_enhanced

# 2. Install dependencies
pip install tensorflow nltk numpy pandas matplotlib seaborn pytest

# 3. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### Train the Model (if `chatbotmodel.h5` is missing)

```bash
python training_py.py
```

### Run the Application

```bash
# Desktop GUI (recommended)
python gui.py

# Command-line interface
python chatbot_py.py
```

---

## ✅ Testing

The project includes **41 comprehensive unit tests** organized into 5 test classes:

```bash
pytest test_chatbot.py -v
```

| Test Class | Tests | What It Validates |
|:-----------|:-----:|:------------------|
| `TestIntentsJSON` | 12 | Data integrity — JSON schema, unique tags, disease coverage |
| `TestEmergencyDetection` | 14 | Emergency keyword detection — 8 positive, 5 negative (parametrized), case-insensitivity |
| `TestBMICalculator` | 7 | BMI formula accuracy, all 4 categories, edge cases (zero height) |
| `TestTrainingInputs` | 4 | Training data validation — types, minimum disease count |
| `TestResponseQuality` | 4 | Response content — emergency numbers, URLs, medicine mentions |
| **Total** | **41** | **All passed ✅ (0.17s)** |

**Testing Philosophy**: Data-driven contract testing — validates data integrity and business logic (emergency detection, BMI) independently from the ML model, ensuring tests run fast without TensorFlow dependency.

---

## 📊 Exploratory Data Analysis

The `Data_Analysis.ipynb` notebook performs EDA on the **Cleveland Heart Disease Dataset** (303 patients, 14 features):

**Key Findings:**
- **Age distribution**: Mean age ~54.4 years
- **Gender split**: 207 male (68%), 96 female (32%)
- **Class balance**: 165 positive (heart disease) vs. 138 negative
- **Analyses**: Distribution plots, cross-tabulations (disease by sex, by chest pain type), correlation heatmaps

**Features analyzed**: `age`, `sex`, `cp` (chest pain type), `trestbps` (resting BP), `chol` (cholesterol), `fbs` (fasting blood sugar), `thalach` (max heart rate), `exang` (exercise angina), `oldpeak` (ST depression), and more.

---

## 🎯 Key Design Decisions

| Decision | Rationale |
|:---------|:----------|
| **Intent-based classification** over rule-based | Scales better with new diseases — just add entries to `intents.json` |
| **Bag-of-Words + Dense NN** over transformers | Lightweight, fast inference on CPU, suitable for the dataset size |
| **Keyword-based emergency detection** runs before ML | Safety-critical — must be deterministic and instant, no false negatives |
| **0.25 confidence threshold** | Filters noise while keeping reasonable recall across 25 intents |
| **Dual entry points** (CLI + GUI) | Supports both development/testing (CLI) and end-user (GUI) workflows |
| **Tests isolated from TensorFlow** | Fast CI/CD — 41 tests in 0.17s without loading the model |
| **Graceful model failure** | GUI launches even without trained model, shows helpful error message |

---

## 📄 Documentation

| Document | Description |
|:---------|:------------|
| `SRS_MedBot_v2.docx` | Software Requirements Specification — functional & non-functional requirements |
| `Project_Plan_MedBot_v2.docx` | Project Plan with Gantt Chart, milestones, and task breakdowns |
| `UML_Diagrams.html` | Interactive UML diagrams — Use Case, Class, and Sequence diagrams |
| `Data_Analysis.ipynb` | Jupyter notebook with exploratory data analysis and visualizations |

---

## ⚠️ Disclaimer

> **MedBot is for EDUCATIONAL PURPOSES ONLY.** It is **NOT** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical concerns. In emergencies, call your local emergency number immediately.

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](medbot_enhanced/LICENSE) file for details.

Copyright © 2021 Amber Kakkar

---

<p align="center">
  <strong>Built with ❤️ for healthcare accessibility</strong><br/>
  <sub>If you found this project useful, consider giving it a ⭐</sub>
</p>
