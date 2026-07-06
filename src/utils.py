import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

models = {
    "Neural Network": model,
    "Logistic Regression": log_model,
    "Random Forest": rf_model,
    "SVM": svm_model
}

results = []

# Create a figure and axes specifically for ROC curves
fig_roc, ax_roc = plt.subplots(figsize=(8,6))

for name, clf in models.items():

    if name == "Neural Network":
        y_prob = clf.predict(X_test).ravel()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)

    precision = report['1.0']['precision']
    recall = report['1.0']['recall']
    f1 = report['1.0']['f1-score']
    auc = roc_auc_score(y_test, y_prob)

    results.append([name, precision, recall, f1, auc])

    # Plot ROC Curve on the dedicated axes (ax_roc)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    # Confusion Matrix Plot - create a new figure and axes for each confusion matrix
    fig_cm, ax_cm = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm) # Plot on specific axes
    ax_cm.set_title(f"{name} - Confusion Matrix")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    fig_cm.show() # Display and close each confusion matrix figure immediately

# After the loop, configure and show the ROC curve figure using its dedicated axes
ax_roc.plot([0,1],[0,1],'k--') # Add diagonal line to the ROC axes
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curve Comparison")
ax_roc.legend()
fig_roc.show()