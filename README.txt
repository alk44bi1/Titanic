TITANIC SURVIVAL PREDICTOR
==========================

A machine learning web app that predicts Titanic passenger survival.


REQUIREMENTS
------------
- Python 3.8+
- pip (Python package manager)


INSTALLATION
------------
1. Open terminal/command prompt
2. Navigate to the titanic folder:
   cd C:\Users\Alk44\OneDrive\Desktop\titanic

3. Install dependencies:
   pip install -r requirements.txt


RUNNING THE APP
---------------
1. From the titanic folder, run:
   python app.py

2. Open your browser and go to:
   http://localhost:5000


FEATURES
--------
- Dark/Light mode toggle (top right corner)
- English/Arabic language support with RTL
- Predicts survival based on passenger details
- Shows confidence percentage


FILES
-----
app.py              - Flask web application
train_model.py      - Script to train the ML model
requirements.txt    - Python dependencies
model/              - Saved machine learning model
templates/          - HTML templates
  base.html         - Base template with styling
  index.html        - Input form
  result.html       - Prediction result


TECH STACK
----------
- Flask (Python web framework)
- scikit-learn (Machine Learning)
- Random Forest Classifier
- HTML/CSS/JavaScript
