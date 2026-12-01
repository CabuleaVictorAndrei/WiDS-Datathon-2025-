from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from models import *
from read_data_files import *


if __name__ == '__main__':
    source_folder_train = 'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/train_tsv/train_tsv'
    source_folder_test = 'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/test_tsv/test_tsv'
    output_file_train = 'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/results/train_correlations.tsv'
    output_file_test = 'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/results/test_correlations.tsv'

    metadata_train = pd.read_csv(
        'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/metadata/training_metadata.csv')
    metadata_test = pd.read_csv(
        'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/metadata/test_metadata.csv')

    base_path_results = 'D:/Facultate/master/Anul 1/sem 1/Fundamentals of machine learning/Proiect/widsdatathon2025-university/results/'


    numerical_cols = metadata_train.select_dtypes(include=['float64', 'int64']).columns
    for col in numerical_cols:
        if col in metadata_train:
            metadata_train[col] = metadata_train[col].fillna(metadata_train[col].mean())
        if col in metadata_test:
            metadata_test[col] = metadata_test[col].fillna(metadata_test[col].mean())


    categorical_cols = metadata_train.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col in metadata_train:
            mode_val = metadata_train[col].mode()[0]
            metadata_train[col] = metadata_train[col].fillna(mode_val)
        if col in metadata_test:
            mode_val = metadata_test[col].mode()[0]
            metadata_test[col] = metadata_test[col].fillna(mode_val)


    train = load_and_merge_data(source_folder_train, output_file_train,metadata_train)
    test = load_and_merge_data(source_folder_test, output_file_test,metadata_test)


    X_train = train.drop(columns=['age', 'participant_id'])
    X_test = test.drop(columns=['participant_id'])

    y_train = train['age']
    y_test = test.iloc[:, 0]


    categorical_cols = X_train.select_dtypes(include=['object']).columns
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns


    encoder = OneHotEncoder(drop='first', handle_unknown='ignore')
    X_train_encoded = encoder.fit_transform(X_train[categorical_cols])
    X_test_encoded = encoder.transform(X_test[categorical_cols])


    X_train_encoded_df = pd.DataFrame(X_train_encoded.todense(),
                                      columns=encoder.get_feature_names_out(categorical_cols),
                                      index=X_train.index)
    X_test_encoded_df = pd.DataFrame(X_test_encoded.todense(),
                                     columns=encoder.get_feature_names_out(categorical_cols),
                                     index=X_test.index)


    X_train_combined = pd.concat([X_train_encoded_df, X_train[numerical_cols]], axis=1)
    X_test_combined = pd.concat([X_test_encoded_df, X_test[numerical_cols]], axis=1)


    knn_imputer = KNNImputer(n_neighbors=5)
    X_train_imputed = knn_imputer.fit_transform(X_train_combined)
    X_test_imputed = knn_imputer.transform(X_test_combined)
    X_train_imputed_df = pd.DataFrame(X_train_imputed, columns=X_train_combined.columns, index=X_train.index)
    X_test_imputed_df = pd.DataFrame(X_test_imputed, columns=X_test_combined.columns, index=X_test.index)
    print(X_train_imputed_df.shape)

    selector = SelectKBest(score_func=f_regression, k=40)
    X_train_selected = selector.fit_transform(X_train_imputed_df, y_train)
    X_test_selected = selector.transform(X_test_imputed_df)
    selected_feature_names = X_train_imputed_df.columns[selector.get_support()]
    print("Selected Features for Polynomial Transformation:", selected_feature_names)


    POLYNOMIAL_DEGREE = 2
    poly = PolynomialFeatures(degree=POLYNOMIAL_DEGREE, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_selected)
    X_test_poly = poly.transform(X_test_selected)

    poly_feature_names = poly.get_feature_names_out(selected_feature_names)
    X_train_poly_df = pd.DataFrame(X_train_poly, columns=poly_feature_names, index=X_train_imputed_df.index)
    X_test_poly_df = pd.DataFrame(X_test_poly, columns=poly_feature_names, index=X_test_imputed_df.index)
    X_train_final = pd.concat([X_train_imputed_df, X_train_poly_df], axis=1)
    X_test_final = pd.concat([X_test_imputed_df, X_test_poly_df], axis=1)


    scaler = StandardScaler()
    X_train_final = scaler.fit_transform(X_train_final)
    X_test_final = scaler.transform(X_test_final)


    print(f"X_train_final shape: {X_train_final.shape}")
    print(f"X_test_final shape: {X_test_final.shape}")


    all_fold_models = {
        'nn': [],
        'lasso': [],
        'ridge': [],
        'xgb': []
    }
    validation_rmse = {
        'nn': [],
        'lasso': [],
        'ridge': [],
        'xgb': []
    }
    validation_r2_scores = {
        'nn': [],
        'lasso': [],
        'ridge': [],
        'xgb': []
    }


    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    with open("training_log.txt", "a") as log_file:
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
            log_message = f"Training fold {fold + 1}/{k_folds}...\n"
            print(log_message)
            log_file.write(log_message)

            X_train_fold, X_val_fold = X_train_final[train_idx], X_train_final[val_idx]
            y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]

            nn_model = neural_network(input_dim=X_train_final.shape[1])
            early_stopping = EarlyStopping(monitor='val_loss', patience=80, restore_best_weights=True, verbose=1)
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', patience=20, factor=0.5, verbose=1)
            nn_model.fit(X_train_fold, y_train_fold, validation_data=(X_val_fold, y_val_fold),
                         epochs=400, batch_size=32, callbacks=[early_stopping, reduce_lr], verbose=0)
            val_preds_nn = nn_model.predict(X_val_fold)
            nn_rmse = np.sqrt(mean_squared_error(y_val_fold, val_preds_nn))
            nn_r2 = r2_score(y_val_fold, val_preds_nn)
            validation_rmse['nn'].append(nn_rmse)
            validation_r2_scores['nn'].append(nn_r2)
            #nn_model.save(f"model_checkpoint_{fold + 1}.h5")
            nn_message = f"Fold {fold + 1} - NN Validation RMSE: {nn_rmse:.4f}, R2 Score: {nn_r2:.4f}\n"
            print(nn_message)
            log_file.write(nn_message)

            lasso = lasso_model()
            lasso.fit(X_train_fold, y_train_fold)
            val_preds_lasso = lasso.predict(X_val_fold)
            lasso_rmse = np.sqrt(mean_squared_error(y_val_fold, val_preds_lasso))
            lasso_r2 = r2_score(y_val_fold, val_preds_lasso)
            validation_rmse['lasso'].append(lasso_rmse)
            validation_r2_scores['lasso'].append(lasso_r2)
            lasso_message = f"Fold {fold + 1} - Lasso Validation RMSE: {lasso_rmse:.4f}, Lasso R2: {lasso_r2:.4f}\n"
            print(lasso_message)
            log_file.write(lasso_message)

            ridge = ridge_model()
            ridge.fit(X_train_fold, y_train_fold)
            val_preds_ridge = ridge.predict(X_val_fold)
            ridge_rmse = np.sqrt(mean_squared_error(y_val_fold, val_preds_ridge))
            ridge_r2 = r2_score(y_val_fold, val_preds_ridge)
            validation_rmse['ridge'].append(ridge_rmse)
            validation_r2_scores['ridge'].append(ridge_r2)
            ridge_message = f"Fold {fold + 1} - Ridge Validation RMSE: {ridge_rmse:.4f}, Ridge R2 Score: {ridge_r2:.4f}\n"
            print(ridge_message)
            log_file.write(ridge_message)

            xgb = xgb_model()
            xgb.fit(X_train_fold, y_train_fold)
            val_preds_xgb = xgb.predict(X_val_fold)
            xgb_rmse = np.sqrt(mean_squared_error(y_val_fold, val_preds_xgb))
            xgb_r2 = r2_score(y_val_fold, val_preds_xgb)
            validation_rmse['xgb'].append(xgb_rmse)
            validation_r2_scores['xgb'].append(xgb_r2)
            xgb_message = f"Fold {fold + 1} - XGB Validation RMSE: {xgb_rmse:.4f}, XGB R2 Score: {xgb_r2:.4f}\n"
            print(xgb_message)
            log_file.write(xgb_message)

            all_fold_models['nn'].append(nn_model)
            all_fold_models['lasso'].append(lasso)
            all_fold_models['ridge'].append(ridge)
            all_fold_models['xgb'].append(xgb)

    fold_nn_predictions = get_model_predictions(all_fold_models['nn'], X_test_final).flatten()
    fold_lasso_predictions = get_model_predictions(all_fold_models['lasso'], X_test_final)
    fold_ridge_predictions = get_model_predictions(all_fold_models['ridge'], X_test_final)
    fold_xgb_predictions = get_model_predictions(all_fold_models['xgb'], X_test_final)


    model_weights_rmse = {}
    for model_name in validation_rmse:
        avg_rmse = np.mean(validation_rmse[model_name])
        model_weights_rmse[model_name] = 1 / avg_rmse if avg_rmse > 0 else 0
    total_weight_rmse = sum(model_weights_rmse.values())
    for model_name in model_weights_rmse:
        model_weights_rmse[model_name] /= total_weight_rmse
    print("Model Weights:", model_weights_rmse)
    final_predictions_rmse = (
            model_weights_rmse['nn'] * fold_nn_predictions +
            model_weights_rmse['lasso'] * fold_lasso_predictions +
            model_weights_rmse['ridge'] * fold_ridge_predictions +
            model_weights_rmse['xgb'] * fold_xgb_predictions
    )
    test_predictions_rmse = test[['participant_id']].copy()
    test_predictions_rmse['age'] = final_predictions_rmse
    output_file_rmse = base_path_results + 'predicted_ages_all_rmse.csv'
    test_predictions_rmse.to_csv(output_file_rmse, index=False)
    print(f"Final weighted predictions (rmse) saved to {output_file_rmse}")


    model_weights_R2 = {}
    for model_name in validation_r2_scores:
        avg_r2 = np.mean(validation_r2_scores[model_name])
        model_weights_R2[model_name] = avg_r2 if avg_r2 > 0 else 0
    total_weight_r2 = sum(model_weights_R2.values())
    for model_name in model_weights_R2:
        model_weights_R2[model_name] /= total_weight_r2
    print("Model Weights:", model_weights_R2)
    final_predictions_r2 = (
            model_weights_R2['nn'] * fold_nn_predictions +
            model_weights_R2['lasso'] * fold_lasso_predictions +
            model_weights_R2['ridge'] * fold_ridge_predictions +
            model_weights_R2['xgb'] * fold_xgb_predictions
    )
    test_predictions_r2 = test[['participant_id']].copy()
    test_predictions_r2['age'] = final_predictions_r2
    output_file_r2 = base_path_results + 'predicted_ages_all_r2.csv'
    test_predictions_r2.to_csv(output_file_r2, index=False)
    print(f"Final weighted predictions (R2) saved to {output_file_r2}")


    final_predictions_combined = (
            (model_weights_rmse['nn'] + model_weights_R2['nn']) / 2 * fold_nn_predictions +
            (model_weights_rmse['lasso'] + model_weights_R2['lasso']) / 2 * fold_lasso_predictions +
            (model_weights_rmse['ridge'] + model_weights_R2['ridge']) / 2 * fold_ridge_predictions +
            (model_weights_rmse['xgb'] + model_weights_R2['xgb']) / 2 * fold_xgb_predictions
    )
    test_predictions_combined = test[['participant_id']].copy()
    test_predictions_combined['age'] = final_predictions_combined
    output_file_combined = base_path_results + 'predicted_ages_all_combined.csv'
    test_predictions_combined.to_csv(output_file_combined, index=False)
    print(f"Final weighted predictions (Combined) saved to {output_file_combined}")
