import pickle
from .utils import clean_text

tfidf = pickle.load(open("model/tfidf.pkl", "rb"))
clf = pickle.load(open("model/classifier.pkl", "rb"))
threshold = float(open("model/threshold.txt").read())

print(f"Loaded classifier. Threshold = {threshold}")

while True:
    text = input("Enter SMS text: ").strip()
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    
    prob = clf.predict_proba(vec)[0][1]
    label = "SPAM" if prob >= threshold else "HAM"

    print(f"Prediction: {label} (prob={prob:.4f})\n")
