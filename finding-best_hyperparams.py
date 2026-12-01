# params = {"alpha": np.logspace(-7, 4, 50)}
#
# lasso = Lasso(max_iter=4000)
# lasso_cv = GridSearchCV(lasso, param_grid=params, cv=kf, verbose=2)
# lasso_cv.fit(X_train_final, y_train)
# print("Best Params {}".format(lasso_cv.best_params_))
# lasso1 = Lasso(alpha=0.07196856730011521)
# lasso1.fit(X_train_final, y_train)
#
#
#
# ridge = Ridge(max_iter=4000)
# ridge_cv = GridSearchCV(ridge, param_grid=params, cv=kf, verbose=2)
# ridge_cv.fit(X_train_final, y_train)
# print("Best Params {}".format(ridge_cv.best_params_))
# best_alpha = ridge_cv.best_params_['alpha']
# ridge_best = Ridge(alpha=best_alpha)
# ridge_best.fit(X_train_final, y_train)
#
#
#
# xgb_param_grid = {
#    'learning_rate': [0.01, 0.05, 0.1],
#    'max_depth': [3, 5, 7],
#    'subsample': [0.6, 0.8, 1.0],
#    'n_estimators': [100, 200, 300, 500]
# }
#
# xgb_grid_search = GridSearchCV(
#    estimator=XGBRegressor(random_state=42, n_jobs=-1),
#    param_grid=xgb_param_grid,
#    cv=kf,
#    scoring='neg_mean_squared_error',
#    verbose=2
# )
#
# print("Starting Grid Search for XGBRegressor...")
# xgb_grid_search.fit(X_train_final, y_train)
#
# best_xgb_params = xgb_grid_search.best_params_
# print(f"Best XGB Parameters: {best_xgb_params}")