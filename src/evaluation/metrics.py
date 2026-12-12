from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score, roc_curve

def classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = [1 if p >= threshold else 0 for p in y_prob]

    results = {}
    results["accuracy"] = float(accuracy_score(y_true, y_pred))
    results["precision"] = float(precision_score(y_true, y_pred))
    results["recall"] = float(recall_score(y_true, y_pred))
    results["f1"] = float(f1_score(y_true, y_pred))
    results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    results["auc"] = float(roc_auc_score(y_true, y_prob))
    return results

def roc_points(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return fpr.tolist(), tpr.tolist()