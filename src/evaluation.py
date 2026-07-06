import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)


def evaluate_models(models, X_test, y_test):

    results = []

    fig_roc, ax_roc = plt.subplots(figsize=(8,6))

    for name, clf in models.items():

        # Neural Network Prediction
        if name == "Neural Network":

            y_prob = clf.predict(X_test).ravel()

            y_pred = (y_prob > 0.5).astype(int)

        else:

            y_pred = clf.predict(X_test)

            y_prob = clf.predict_proba(X_test)[:,1]

        # Classification Report

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True
        )

        precision = report['1']['precision']
        recall = report['1']['recall']
        f1 = report['1']['f1-score']
        auc = roc_auc_score(y_test,y_prob)

        results.append([
            name,
            precision,
            recall,
            f1,
            auc
        ])

        # Confusion Matrix

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        plt.figure(figsize=(5,4))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues'
        )

        plt.title(f"{name} Confusion Matrix")

        plt.xlabel("Predicted")

        plt.ylabel("Actual")

        plt.show()

        # ROC

        fpr,tpr,_ = roc_curve(
            y_test,
            y_prob
        )

        ax_roc.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc:.3f})"
        )

    ax_roc.plot([0,1],[0,1],'k--')

    ax_roc.set_title("ROC Curve Comparison")

    ax_roc.set_xlabel("False Positive Rate")

    ax_roc.set_ylabel("True Positive Rate")

    ax_roc.legend()

    plt.show()

    return pd.DataFrame(
        results,
        columns=[
            "Model",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ]
    )