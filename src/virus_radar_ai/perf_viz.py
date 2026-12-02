"""
Allows us to look at the performance of any given classifier regarding the
pathogeneicity of a sequence
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import precision_recall_curve

def display_metrics(model, X_test_transformed, y_test, desired_recall=None):

    y_pred = model.predict(X_test_transformed)
    precision, recall, threshold = precision_recall_curve(y_test, y_pred)

    scores = pd.DataFrame({'threshold':threshold,
                        'precision': precision[:-1],
                        'recall':recall[:-1]})

    plt.plot(scores['recall'],scores['precision'])
    plt.ylabel('precision')
    plt.xlabel('recall')

    custom_threshold = scores[scores['recall'] >= desired_recall].threshold.max()
    if(desired_recall != None):
        y_pred_custom = np.array([(k > custom_threshold) for k in y_pred])
        print('Accuracy =', round(accuracy_score(y_test, y_pred_custom), 2))
        print('Precision =', round(precision_score(y_test, y_pred_custom), 2))
        print('Recall =', round(recall_score(y_test, y_pred_custom), 2))
        print('F1 score =', round(f1_score(y_test, y_pred_custom), 2))
    else:
        print('Accuracy =', round(accuracy_score(y_test, y_pred), 2))
        print('Precision =', round(precision_score(y_test, y_pred), 2))
        print('Recall =', round(recall_score(y_test, y_pred), 2))
        print('F1 score =', round(f1_score(y_test, y_pred), 2))

def plot_history(history, title='', axs=None, exp_name=""):
    if axs is not None:
        ax1, ax2 = axs
    else:
        f, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    if len(exp_name) > 0 and exp_name[0] != '_':
        exp_name = '_' + exp_name
    ax1.plot(history.history['loss'], label = 'train' + exp_name)
    ax1.plot(history.history['val_loss'], label = 'val' + exp_name)
    ax1.set_ylim(0., 2.2)
    ax1.set_title('loss')
    ax1.legend()

    ax2.plot(history.history['accuracy'], label='train accuracy'  + exp_name)
    ax2.plot(history.history['val_accuracy'], label='val accuracy'  + exp_name)
    ax2.set_ylim(0.25, 1.)
    ax2.set_title('Accuracy')
    ax2.legend()
    return (ax1, ax2)
