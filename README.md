Love Message Analyzer
This project is a small app that checks whether a short message sounds positive or negative using a Transformer model.
 Files
app.py – the web app (built with Streamlit)
train.py – used if you want to train the model
eval.py – checks how well the model works
 Setup

Create and activate a virtual environment, then install dependencies:

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Train the Model (Optional)

If you want to train the model yourself:

.venv/bin/python train.py
Evaluate the Model

Run evaluation with the default built-in dataset:

.venv/bin/python eval.py

Or test it on the benchmark validation split (if downloads are supported):

.venv/bin/python eval.py --dataset sst2 --max-samples 1000
Run the App

Start the web app:

.venv/bin/streamlit run app.py
