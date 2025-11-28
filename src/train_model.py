import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from .utils import load_dataset, clean_text

DATA_PATH = "data/spam.csv"

print("Loading dataset...")
df = load_dataset(DATA_PATH)

X = df["text"]
y = df["label"]

print(f"HAM: {sum(y==0)}, SPAM: {sum(y==1)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),   
    sublinear_tf=True
)

print("Vectorizing text...")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# To fix the imbalance between the ham and spam using Logistic Regression with class weights.
clf = LogisticRegression(
    class_weight="balanced",  
    max_iter=1000
)

print("Training model...")
clf.fit(X_train_tfidf, y_train)

print("\nEvaluation Results:")
y_pred = clf.predict(X_test_tfidf)
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nTuning probability threshold...")
probs = clf.predict_proba(X_test_tfidf)[:, 1]

best_f1 = 0
best_threshold = 0.5

for threshold in [i/100 for i in range(5, 51)]:
    pred_thr = (probs >= threshold).astype(int)
    from sklearn.metrics import f1_score
    f1 = f1_score(y_test, pred_thr)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"Best threshold: {best_threshold} (F1={best_f1:.4f})")

# Savethe trained model files
print("Saving model...")
with open("model/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("model/classifier.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("model/threshold.txt", "w") as f:
    f.write(str(best_threshold))

print("Training complete!")
