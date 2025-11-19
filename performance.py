import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings("ignore")

# Load the ensemble model
ensemble_data = joblib.load("enhanced_ensemble_model.pkl")

# Extract data
models = ensemble_data['models']
feature_methods = ensemble_data['feature_methods']
final_predictions = ensemble_data['predictions']
method_predictions = ensemble_data['method_predictions']

# Load original data for labels
library_df = pd.read_csv('library.csv')
positives_df = pd.read_csv('positives.csv')
library_df['label'] = library_df['ID'].isin(positives_df['ID']).astype(int)
labels = library_df['label'].to_numpy()

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_comprehensive_analysis():
    """Create a comprehensive analysis of the ensemble model"""
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(20, 24))
    
    # 1. ROC Curves Comparison
    plt.subplot(4, 3, 1)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for i, method in enumerate(feature_methods):
        if i < method_predictions.shape[1]:
            method_preds = method_predictions[:, i]
            if len(np.unique(method_preds)) > 1:
                fpr, tpr, _ = roc_curve(labels, method_preds)
                auc = roc_auc_score(labels, method_preds)
                plt.plot(fpr, tpr, color=colors[i], label=f'{method.upper()} (AUC={auc:.3f})')
    
    # Ensemble ROC
    if len(np.unique(final_predictions)) > 1:
        fpr, tpr, _ = roc_curve(labels, final_predictions)
        auc = roc_auc_score(labels, final_predictions)
        plt.plot(fpr, tpr, 'k-', linewidth=3, label=f'Ensemble (AUC={auc:.3f})')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curves
    plt.subplot(4, 3, 2)
    baseline = np.sum(labels) / len(labels)
    plt.axhline(y=baseline, color='k', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.3f})')
    
    for i, method in enumerate(feature_methods):
        if i < method_predictions.shape[1]:
            method_preds = method_predictions[:, i]
            if len(np.unique(method_preds)) > 1:
                precision, recall, _ = precision_recall_curve(labels, method_preds)
                ap = average_precision_score(labels, method_preds)
                plt.plot(recall, precision, color=colors[i], label=f'{method.upper()} (AP={ap:.3f})')
    
    # Ensemble PR
    if len(np.unique(final_predictions)) > 1:
        precision, recall, _ = precision_recall_curve(labels, final_predictions)
        ap = average_precision_score(labels, final_predictions)
        plt.plot(recall, precision, 'k-', linewidth=3, label=f'Ensemble (AP={ap:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Feature Method Performance Comparison
    plt.subplot(4, 3, 3)
    method_aucs = []
    method_aps = []
    method_names = []
    
    for i, method in enumerate(feature_methods):
        if i < method_predictions.shape[1]:
            method_preds = method_predictions[:, i]
            if len(np.unique(method_preds)) > 1:
                auc = roc_auc_score(labels, method_preds)
                ap = average_precision_score(labels, method_preds)
                method_aucs.append(auc)
                method_aps.append(ap)
                method_names.append(method.upper())
    
    x = np.arange(len(method_names))
    width = 0.35
    
    plt.bar(x - width/2, method_aucs, width, label='AUC', alpha=0.7)
    plt.bar(x + width/2, method_aps, width, label='AP', alpha=0.7)
    
    plt.xlabel('Feature Selection Method')
    plt.ylabel('Score')
    plt.title('Method Performance Comparison')
    plt.xticks(x, method_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Prediction Score Distribution
    plt.subplot(4, 3, 4)
    plt.hist(final_predictions[labels == 0], bins=50, alpha=0.7, label='Negatives', density=True)
    plt.hist(final_predictions[labels == 1], bins=50, alpha=0.7, label='Positives', density=True)
    plt.xlabel('Prediction Score')
    plt.ylabel('Density')
    plt.title('Score Distribution by Class')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Calibration Curve
    plt.subplot(4, 3, 5)
    fraction_of_positives, mean_predicted_value = calibration_curve(labels, final_predictions, n_bins=10)
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Ensemble")
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Confusion Matrix
    plt.subplot(4, 3, 6)
    binary_preds = (final_predictions > 0.5).astype(int)
    cm = confusion_matrix(labels, binary_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'], 
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 7. Method Agreement Heatmap
    plt.subplot(4, 3, 7)
    # Calculate correlation between methods
    method_corr = np.corrcoef(method_predictions.T)
    mask = np.triu(np.ones_like(method_corr, dtype=bool))
    sns.heatmap(method_corr, mask=mask, annot=True, cmap='coolwarm', center=0,
                xticklabels=[m.upper() for m in feature_methods],
                yticklabels=[m.upper() for m in feature_methods])
    plt.title('Method Prediction Correlation')
    
    # 8. Threshold Analysis
    plt.subplot(4, 3, 8)
    thresholds = np.linspace(0, 1, 101)
    precisions, recalls, f1s = [], [], []
    
    for thresh in thresholds:
        binary_preds = (final_predictions > thresh).astype(int)
        if np.sum(binary_preds) > 0:  # Avoid division by zero
            precision = np.sum((binary_preds == 1) & (labels == 1)) / np.sum(binary_preds)
            recall = np.sum((binary_preds == 1) & (labels == 1)) / np.sum(labels)
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        else:
            precision = 0
            recall = 0
            f1 = 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    
    plt.plot(thresholds, precisions, label='Precision', linewidth=2)
    plt.plot(thresholds, recalls, label='Recall', linewidth=2)
    plt.plot(thresholds, f1s, label='F1 Score', linewidth=2)
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Threshold Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 9. Top Predictions Analysis
    plt.subplot(4, 3, 9)
    top_percentiles = [1, 5, 10, 20, 50]
    enrichment_factors = []
    
    for percentile in top_percentiles:
        threshold = np.percentile(final_predictions, 100 - percentile)
        selected = final_predictions >= threshold
        if np.sum(selected) > 0:
            enrichment = (np.sum(labels[selected]) / np.sum(selected)) / (np.sum(labels) / len(labels))
        else:
            enrichment = 0
        enrichment_factors.append(enrichment)
    
    plt.bar(range(len(top_percentiles)), enrichment_factors, alpha=0.7)
    plt.xlabel('Top % of Predictions')
    plt.ylabel('Enrichment Factor')
    plt.title('Enrichment in Top Predictions')
    plt.xticks(range(len(top_percentiles)), [f'Top {p}%' for p in top_percentiles])
    plt.grid(True, alpha=0.3)
    
    # 10. Model Diversity Analysis
    plt.subplot(4, 3, 10)
    # Calculate standard deviation of predictions across methods
    pred_std = np.std(method_predictions, axis=1)
    
    # Bin by prediction confidence
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    diversity_by_confidence = []
    
    for i in range(len(bins) - 1):
        mask = (final_predictions >= bins[i]) & (final_predictions < bins[i + 1])
        if np.sum(mask) > 0:
            diversity_by_confidence.append(np.mean(pred_std[mask]))
        else:
            diversity_by_confidence.append(0)
    
    plt.plot(bin_centers, diversity_by_confidence, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Method Diversity (Std Dev)')
    plt.title('Model Diversity vs Confidence')
    plt.grid(True, alpha=0.3)
    
    # 11. Learning Curves (if available)
    plt.subplot(4, 3, 11)
    # Extract AUC values from different folds if available
    fold_aucs = []
    for model in models:
        if 'best_auc' in model:
            fold_aucs.append(model['best_auc'])
    
    if fold_aucs:
        method_fold_aucs = {}
        for model in models:
            method = model['feature_method']
            if method not in method_fold_aucs:
                method_fold_aucs[method] = []
            method_fold_aucs[method].append(model['best_auc'])
        
        # Plot boxplot of fold performances
        methods_for_box = list(method_fold_aucs.keys())
        aucs_for_box = [method_fold_aucs[method] for method in methods_for_box]
        
        plt.boxplot(aucs_for_box, labels=[m.upper() for m in methods_for_box])
        plt.ylabel('Validation AUC')
        plt.title('Cross-Validation Performance')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No fold data available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Cross-Validation Performance')
    
    # 12. Prediction Confidence vs Accuracy
    plt.subplot(4, 3, 12)
    # Bin predictions by confidence (distance from 0.5)
    confidence = np.abs(final_predictions - 0.5)
    confidence_bins = np.linspace(0, 0.5, 11)
    bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
    
    accuracies = []
    for i in range(len(confidence_bins) - 1):
        mask = (confidence >= confidence_bins[i]) & (confidence < confidence_bins[i + 1])
        if np.sum(mask) > 0:
            binary_preds = (final_predictions[mask] > 0.5).astype(int)
            accuracy = np.mean(binary_preds == labels[mask])
            accuracies.append(accuracy)
        else:
            accuracies.append(0)
    
    plt.plot(bin_centers, accuracies, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Accuracy')
    plt.title('Confidence vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comprehensive_ensemble_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_individual_method_analysis():
    """Plot detailed analysis for each feature selection method"""
    
    n_methods = len(feature_methods)
    fig, axes = plt.subplots(n_methods, 4, figsize=(16, 4 * n_methods))
    
    if n_methods == 1:
        axes = axes.reshape(1, -1)
    
    for i, method in enumerate(feature_methods):
        if i < method_predictions.shape[1]:
            method_preds = method_predictions[:, i]
            
            # ROC Curve
            if len(np.unique(method_preds)) > 1:
                fpr, tpr, _ = roc_curve(labels, method_preds)
                auc = roc_auc_score(labels, method_preds)
                axes[i, 0].plot(fpr, tpr, linewidth=2, label=f'AUC = {auc:.3f}')
                axes[i, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[i, 0].set_title(f'{method.upper()} - ROC Curve')
            axes[i, 0].set_xlabel('False Positive Rate')
            axes[i, 0].set_ylabel('True Positive Rate')
            axes[i, 0].legend()
            axes[i, 0].grid(True, alpha=0.3)
            
            # Precision-Recall Curve
            if len(np.unique(method_preds)) > 1:
                precision, recall, _ = precision_recall_curve(labels, method_preds)
                ap = average_precision_score(labels, method_preds)
                axes[i, 1].plot(recall, precision, linewidth=2, label=f'AP = {ap:.3f}')
                baseline = np.sum(labels) / len(labels)
                axes[i, 1].axhline(y=baseline, color='k', linestyle='--', alpha=0.5)
            axes[i, 1].set_title(f'{method.upper()} - PR Curve')
            axes[i, 1].set_xlabel('Recall')
            axes[i, 1].set_ylabel('Precision')
            axes[i, 1].legend()
            axes[i, 1].grid(True, alpha=0.3)
            
            # Score Distribution
            axes[i, 2].hist(method_preds[labels == 0], bins=30, alpha=0.7, label='Negatives', density=True)
            axes[i, 2].hist(method_preds[labels == 1], bins=30, alpha=0.7, label='Positives', density=True)
            axes[i, 2].set_title(f'{method.upper()} - Score Distribution')
            axes[i, 2].set_xlabel('Prediction Score')
            axes[i, 2].set_ylabel('Density')
            axes[i, 2].legend()
            axes[i, 2].grid(True, alpha=0.3)
            
            # Calibration Plot
            if len(np.unique(method_preds)) > 1:
                fraction_of_positives, mean_predicted_value = calibration_curve(labels, method_preds, n_bins=10)
                axes[i, 3].plot(mean_predicted_value, fraction_of_positives, "s-", label=method.upper())
                axes[i, 3].plot([0, 1], [0, 1], "k:", label="Perfect calibration")
            axes[i, 3].set_title(f'{method.upper()} - Calibration')
            axes[i, 3].set_xlabel('Mean Predicted Probability')
            axes[i, 3].set_ylabel('Fraction of Positives')
            axes[i, 3].legend()
            axes[i, 3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('individual_method_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_agreement_analysis():
    """Analyze agreement between different models"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Method Agreement Scatter Plot
    if len(feature_methods) >= 2:
        method1_preds = method_predictions[:, 0]
        method2_preds = method_predictions[:, 1]
        
        # Color points by true label
        colors = ['red' if label == 1 else 'blue' for label in labels]
        axes[0, 0].scatter(method1_preds, method2_preds, c=colors, alpha=0.6)
        axes[0, 0].set_xlabel(f'{feature_methods[0].upper()} Predictions')
        axes[0, 0].set_ylabel(f'{feature_methods[1].upper()} Predictions')
        axes[0, 0].set_title('Method Agreement')
        axes[0, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add correlation coefficient
        corr = np.corrcoef(method1_preds, method2_preds)[0, 1]
        axes[0, 0].text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=axes[0, 0].transAxes, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 2. Agreement by Prediction Confidence
    pred_agreement = np.std(method_predictions, axis=1)
    confidence_bins = np.linspace(0, 1, 11)
    bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
    
    agreement_by_confidence = []
    for i in range(len(confidence_bins) - 1):
        mask = (final_predictions >= confidence_bins[i]) & (final_predictions < confidence_bins[i + 1])
        if np.sum(mask) > 0:
            agreement_by_confidence.append(np.mean(pred_agreement[mask]))
        else:
            agreement_by_confidence.append(0)
    
    axes[0, 1].plot(bin_centers, agreement_by_confidence, 'o-', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('Prediction Score')
    axes[0, 1].set_ylabel('Method Disagreement (Std Dev)')
    axes[0, 1].set_title('Method Agreement vs Prediction')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Ensemble vs Individual Methods
    axes[1, 0].scatter(final_predictions, method_predictions[:, 0], alpha=0.6, label=feature_methods[0].upper())
    if len(feature_methods) > 1:
        axes[1, 0].scatter(final_predictions, method_predictions[:, 1], alpha=0.6, label=feature_methods[1].upper())
    axes[1, 0].set_xlabel('Ensemble Predictions')
    axes[1, 0].set_ylabel('Individual Method Predictions')
    axes[1, 0].set_title('Ensemble vs Individual Methods')
    axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Error Analysis
    binary_ensemble = (final_predictions > 0.5).astype(int)
    correct_mask = (binary_ensemble == labels)
    
    axes[1, 1].hist(final_predictions[correct_mask], bins=30, alpha=0.7, label='Correct', density=True)
    axes[1, 1].hist(final_predictions[~correct_mask], bins=30, alpha=0.7, label='Incorrect', density=True)
    axes[1, 1].set_xlabel('Prediction Score')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Prediction Distribution by Correctness')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_agreement_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_performance_report():
    """Generate a comprehensive performance report"""
    
    print("=" * 60)
    print("ENHANCED ENSEMBLE MODEL PERFORMANCE REPORT")
    print("=" * 60)
    
    # Overall Performance
    print("\n1. OVERALL ENSEMBLE PERFORMANCE")
    print("-" * 40)
    auc = roc_auc_score(labels, final_predictions)
    ap = average_precision_score(labels, final_predictions)
    
    binary_preds = (final_predictions > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, binary_preds).ravel()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"AUC-ROC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall (Sensitivity): {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Individual Method Performance
    print("\n2. INDIVIDUAL METHOD PERFORMANCE")
    print("-" * 40)
    for i, method in enumerate(feature_methods):
        if i < method_predictions.shape[1]:
            method_preds = method_predictions[:, i]
            if len(np.unique(method_preds)) > 1:
                method_auc = roc_auc_score(labels, method_preds)
                method_ap = average_precision_score(labels, method_preds)
                print(f"{method.upper():15} - AUC: {method_auc:.4f}, AP: {method_ap:.4f}")
    
    # Cross-Validation Summary
    print("\n3. CROSS-VALIDATION SUMMARY")
    print("-" * 40)
    fold_aucs = [model['best_auc'] for model in models if 'best_auc' in model]
    if fold_aucs:
        print(f"Mean CV AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
        print(f"Min CV AUC: {np.min(fold_aucs):.4f}")
        print(f"Max CV AUC: {np.max(fold_aucs):.4f}")
    
    # Model Diversity
    print("\n4. MODEL DIVERSITY")
    print("-" * 40)
    method_corr = np.corrcoef(method_predictions.T)
    print("Method Correlation Matrix:")
    for i, method1 in enumerate(feature_methods):
        for j, method2 in enumerate(feature_methods):
            if i <= j and i < len(method_corr) and j < len(method_corr):
                print(f"{method1.upper():10} vs {method2.upper():10}: {method_corr[i,j]:.4f}")
    
    # Top Predictions Analysis
    print("\n5. TOP PREDICTIONS ANALYSIS")
    print("-" * 40)
    for percentile in [1, 5, 10, 20]:
        threshold = np.percentile(final_predictions, 100 - percentile)
        selected = final_predictions >= threshold
        if np.sum(selected) > 0:
            hit_rate = np.sum(labels[selected]) / np.sum(selected)
            enrichment = hit_rate / (np.sum(labels) / len(labels))
            print(f"Top {percentile:2d}%: Hit Rate = {hit_rate:.4f}, Enrichment = {enrichment:.2f}x")

# Run all analyses
if __name__ == "__main__":
    print("Generating comprehensive ensemble model analysis...")
    
    # Generate performance report
    generate_performance_report()
    
    # Create all plots
    plot_comprehensive_analysis()
    plot_individual_method_analysis()
    plot_model_agreement_analysis()
    
    print("\nAnalysis complete! Generated files:")
    print("- comprehensive_ensemble_analysis.png")
    print("- individual_method_analysis.png") 
    print("- model_agreement_analysis.png")
