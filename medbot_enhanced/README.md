# MedBot v2.0 — AI-Powered Healthcare Chatbot

> Academic Project — Software Engineering and Project Management  
> Team: Samarth Kumar Pal, Rakesh Kumar, Amber Kakkar, Akash Upadhyay

---

## Diseases Covered (v2.0)

Common Cold, Fever, Diabetes, Depression, Asthma, COVID-19 (NEW), Hypertension (NEW), Malaria (NEW), Heart Disease (NEW)

---

## New Features in v2.0

- Emergency Detection: detects keywords like "chest pain" / "heart attack" and shows popup with 108/911/999
- BMI Calculator: Tools menu, calculates BMI category
- Save Chat Log: File > Save Chat Log saves conversation to .txt
- More Diseases: COVID-19, Hypertension, Malaria, Heart Disease added
- Emergency Contacts: Tools > Emergency Contacts

---

## Project Structure

```
gui.py                    <- Main app (run this)
chatbot_py.py             <- NLP chatbot logic
training_py.py            <- Train model (run once)
intents.json              <- Intent dataset (9 diseases)
chatbotmodel.h5           <- Trained Keras model
words.pkl / classes.pkl   <- Vocabulary pickles
heart-disease.csv         <- Heart disease dataset
Data_Analysis.ipynb       <- Exploratory data analysis
test_chatbot.py           <- Unit tests (41 tests, run: pytest test_chatbot.py -v)
SRS_MedBot_v2.docx        <- Software Requirements Specification
Project_Plan_MedBot_v2.docx <- Project Plan + Gantt chart
UML_Diagrams.html         <- Use Case, Class, Sequence diagrams (open in browser)
```

---

## How to Run

```bash
# Install dependencies
pip install tensorflow nltk numpy pytest
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"

# Train model (if chatbotmodel.h5 missing)
python training_py.py

# Run the app
python gui.py

# Run tests
pytest test_chatbot.py -v
```

---

## Test Results

```
pytest test_chatbot.py -v
41 passed in 0.17s
```

---

## Disclaimer

MedBot is for EDUCATIONAL PURPOSES ONLY. It is NOT a substitute for professional medical advice. Always consult a qualified doctor.
