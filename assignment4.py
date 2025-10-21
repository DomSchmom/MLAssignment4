import os, json
import pandas as pd
from rf_starter import load_datasets, sweep_depth_with_train, plot_depth_train_test_per_dataset, \
    plot_summary_depth_gap_all_datasets, sweep_trees_vs_depth_with_train, plot_trees_vs_depth_heatmaps_train_test, \
    plot_summary_trees_vs_depth_best_all_datasets_train_test, sweep_max_features_at_best_depth_with_train, \
    plot_max_features_train_test_per_dataset, plot_summary_maxfeatures_gap_all_datasets, \
    sweep_depth_x_max_features_with_train, plot_depth_x_max_features_heatmaps_train_test, \
    plot_summary_depth_x_max_features_best_all_datasets_train_test, find_best_depths_from_trainaware

OUTDIR = 'rf_outputs'
PLOT_ACCURACY = False
PLOT_ROC = False
PLOT_F1 = True
PLOT_LOGLOSS = False
USE_OOB_FOR_TRAIN = True
CV_FOLDS = 5
BASE_N_TREES = 100
BASE_MAX_FEATURES = 'sqrt'
BASE_MAX_SAMPLES = None
DATASETS_TO_USE = ['letter', 'digits', 'breast_cancer']
DEPTHS = [1, 3, 5, 10, 15, 30, 50, None]
N_TREES_LIST = [3, 10, 50, 100, 500]
MAX_FEATURES_GRID = ['sqrt', 'log2', 1.0, 0.2, 0.4, 0.6, 0.8]
RUN_DEPTH_SWEEP = True
RUN_TREES_VS_DEPTH = True
RUN_MAX_FEATURES_AT_BEST_DEPTH = True
RUN_DEPTH_X_MAX_FEATURES = True


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    datasets = load_datasets(include=DATASETS_TO_USE)

    if RUN_DEPTH_SWEEP:
        df_depth_train = sweep_depth_with_train(datasets, DEPTHS, n_estimators=BASE_N_TREES,
                                                max_features=BASE_MAX_FEATURES, max_samples=BASE_MAX_SAMPLES,
                                                cv_folds=CV_FOLDS)
        df_depth_train.to_csv(os.path.join(OUTDIR, 'sweep_depth_with_train.csv'), index=False)
        if PLOT_ACCURACY:
            plot_depth_train_test_per_dataset(df_depth_train, 'accuracy', OUTDIR)
            plot_summary_depth_gap_all_datasets(df_depth_train, 'accuracy', OUTDIR)
        if PLOT_ROC:
            plot_depth_train_test_per_dataset(df_depth_train, 'auc', OUTDIR)
            plot_summary_depth_gap_all_datasets(df_depth_train, 'auc', OUTDIR)
        if PLOT_F1:
            plot_depth_train_test_per_dataset(df_depth_train, 'f1', OUTDIR)
            plot_summary_depth_gap_all_datasets(df_depth_train, 'f1', OUTDIR)
        if PLOT_LOGLOSS:
            plot_depth_train_test_per_dataset(df_depth_train, 'log_loss', OUTDIR)
            plot_summary_depth_gap_all_datasets(df_depth_train, 'log_loss', OUTDIR)

    else:
        df_depth_train = pd.read_csv(os.path.join(OUTDIR, 'sweep_depth_with_train.csv'))

    if RUN_TREES_VS_DEPTH:
        df_tvd_train = sweep_trees_vs_depth_with_train(datasets, DEPTHS, N_TREES_LIST, max_features=BASE_MAX_FEATURES,
                                                       max_samples=BASE_MAX_SAMPLES, cv_folds=CV_FOLDS)
        df_tvd_train.to_csv(os.path.join(OUTDIR, 'sweep_trees_vs_depth_with_train.csv'), index=False)

        if PLOT_ACCURACY:
            for split in ['train', 'test']:
                plot_trees_vs_depth_heatmaps_train_test(df_tvd_train, 'accuracy', split, OUTDIR)
                plot_summary_trees_vs_depth_best_all_datasets_train_test(df_tvd_train, 'accuracy', split, OUTDIR)
        if PLOT_ROC:
            for split in ['train', 'test']:
                plot_trees_vs_depth_heatmaps_train_test(df_tvd_train, 'auc', split, OUTDIR)
                plot_summary_trees_vs_depth_best_all_datasets_train_test(df_tvd_train, 'auc', split, OUTDIR)
        if PLOT_F1:
            for split in ['train', 'test']:
                plot_trees_vs_depth_heatmaps_train_test(df_tvd_train, 'f1', split, OUTDIR)
                plot_summary_trees_vs_depth_best_all_datasets_train_test(df_tvd_train, 'f1', split, OUTDIR)
        if PLOT_LOGLOSS:
            for split in ['train', 'test']:
                plot_trees_vs_depth_heatmaps_train_test(df_tvd_train, 'log_loss', split, OUTDIR)
                plot_summary_trees_vs_depth_best_all_datasets_train_test(df_tvd_train, 'log_loss', split, OUTDIR)

    if RUN_MAX_FEATURES_AT_BEST_DEPTH:

        best_depths = find_best_depths_from_trainaware(df_depth_train, metric='test_accuracy_mean')
        with open(os.path.join(OUTDIR, 'best_depths.json'), 'w') as f:
            json.dump(best_depths, f, indent=2)
        df_mf_train = sweep_max_features_at_best_depth_with_train(datasets, best_depths, n_estimators=BASE_N_TREES,
                                                                  max_samples=BASE_MAX_SAMPLES, cv_folds=CV_FOLDS,
                                                                  use_oob_for_train=USE_OOB_FOR_TRAIN)
        df_mf_train.to_csv(os.path.join(OUTDIR, 'sweep_max_features_at_best_depth_with_train.csv'), index=False)
        if PLOT_ACCURACY:
            plot_max_features_train_test_per_dataset(df_mf_train, 'accuracy', OUTDIR)
            plot_summary_maxfeatures_gap_all_datasets(df_mf_train, 'accuracy', OUTDIR)
        if PLOT_ROC:
            plot_max_features_train_test_per_dataset(df_mf_train, 'auc', OUTDIR)
            plot_summary_maxfeatures_gap_all_datasets(df_mf_train, 'auc', OUTDIR)
        if PLOT_F1:
            plot_max_features_train_test_per_dataset(df_mf_train, 'f1', OUTDIR)
            plot_summary_maxfeatures_gap_all_datasets(df_mf_train, 'f1', OUTDIR)
        if PLOT_LOGLOSS:
            plot_max_features_train_test_per_dataset(df_mf_train, 'log_loss', OUTDIR)
            plot_summary_maxfeatures_gap_all_datasets(df_mf_train, 'log_loss', OUTDIR)

    if RUN_DEPTH_X_MAX_FEATURES:
        df_dxmf_train = sweep_depth_x_max_features_with_train(datasets, DEPTHS, MAX_FEATURES_GRID,
                                                              n_estimators=BASE_N_TREES, max_samples=BASE_MAX_SAMPLES,
                                                              cv_folds=CV_FOLDS)
        df_dxmf_train.to_csv(os.path.join(OUTDIR, 'sweep_depth_x_max_features_with_train.csv'), index=False)
        if PLOT_ACCURACY:
            for split in ['train', 'test']:
                plot_depth_x_max_features_heatmaps_train_test(df_dxmf_train, 'accuracy', split, OUTDIR)
                plot_summary_depth_x_max_features_best_all_datasets_train_test(df_dxmf_train, 'accuracy', split, OUTDIR)
        if PLOT_ROC:
            for split in ['train', 'test']:
                plot_depth_x_max_features_heatmaps_train_test(df_dxmf_train, 'auc', split, OUTDIR)
                plot_summary_depth_x_max_features_best_all_datasets_train_test(df_dxmf_train, 'auc', split, OUTDIR)
        if PLOT_F1:
            for split in ['train', 'test']:
                plot_depth_x_max_features_heatmaps_train_test(df_dxmf_train, 'f1', split, OUTDIR)
                plot_summary_depth_x_max_features_best_all_datasets_train_test(df_dxmf_train, 'f1', split, OUTDIR)
        if PLOT_LOGLOSS:
            for split in ['train', 'test']:
                plot_depth_x_max_features_heatmaps_train_test(df_dxmf_train, 'log_loss', split, OUTDIR)
                plot_summary_depth_x_max_features_best_all_datasets_train_test(df_dxmf_train, 'log_loss', split, OUTDIR)
    with open(os.path.join(OUTDIR, 'README.txt'), 'w') as f:
        f.write(
            'Outputs (train-aware):\n- sweep_depth_with_train.csv\n- sweep_trees_vs_depth_with_train.csv (if Phase 2 enabled)\n- sweep_max_features_at_best_depth_with_train.csv (if Phase 3 enabled)\n- sweep_depth_x_max_features_with_train.csv (if Phase 4 enabled)\n- Per-dataset plots: train vs test curves or heatmaps, depending on phase\n- Combined gap plots for all datasets\n')


if __name__ == '__main__':
    main()