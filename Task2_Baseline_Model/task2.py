import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
train_df = pd.read_csv("../data/train.csv")
val_df = pd.read_csv("../data/validation.csv")
X_train = train_df["text"]
X_val = val_df["text"]
os.makedirs("models", exist_ok=True)
def train_model(target):
    y_train = train_df[target]
    y_val = val_df[target]
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    parameters = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "classifier__C": [0.1, 1, 10]
    }

    grid = GridSearchCV(
        pipeline,
        parameters,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")

    print("\n", target.upper(), "MODEL RESULTS")
    print("Best Parameters:", grid.best_params_)
    print("Best CV Macro F1:", round(grid.best_score_, 4))
    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation Macro F1:", round(macro_f1, 4))
    print("Confusion Matrix:\n", confusion_matrix(y_val, predictions))
    print("Classification Report:\n", classification_report(y_val, predictions))
    joblib.dump(model, f"models/{target}_model.joblib")
    return model, predictions
category_model, category_predictions = train_model("category")
priority_model, priority_predictions = train_model("priority")

category_wrong = val_df[category_predictions != val_df["category"].values].copy()
category_wrong["label"] = "category"
category_wrong["actual"] = category_wrong["category"]
category_wrong["predicted"] = category_predictions[
    category_predictions != val_df["category"].values
]

priority_wrong = val_df[priority_predictions != val_df["priority"].values].copy()
priority_wrong["label"] = "priority"
priority_wrong["actual"] = priority_wrong["priority"]
priority_wrong["predicted"] = priority_predictions[
    priority_predictions != val_df["priority"].values
]
errors = pd.concat([category_wrong, priority_wrong])
print("\n10 MOST CONFUSING TICKET EXAMPLES")

if errors.empty:
    print("No misclassified tickets found.")
else:
    errors = errors[["text", "label", "actual", "predicted"]].head(10)

    for _, row in errors.iterrows():
        print("\nTicket:", row["text"])
        print("Label:", row["label"])
        print("Actual:", row["actual"])
        print("Predicted:", row["predicted"])
        print("Possible reason: Similar wording or insufficient context.")

    errors.to_csv("models/confusing_examples.csv", index=False)
def character_model(target):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, train_df[target])
    predictions = model.predict(X_val)

    print("\nTarget:", target)
    print("Character N-gram Accuracy:",
          accuracy_score(val_df[target], predictions))
    print("Character N-gram Macro F1:",
          f1_score(val_df[target], predictions, average="macro"))

    joblib.dump(model, f"models/{target}_char_model.joblib")

character_model("category")
character_model("priority")
print("\nFINAL RESULTS")
print(
    f"Category: accuracy {accuracy_score(val_df['category'], category_predictions):.2f}, "
    f"macro F1 {f1_score(val_df['category'], category_predictions, average='macro'):.2f}"
)
print(
    f"Priority: accuracy {accuracy_score(val_df['priority'], priority_predictions):.2f}, "
    f"macro F1 {f1_score(val_df['priority'], priority_predictions, average='macro'):.2f}"
)