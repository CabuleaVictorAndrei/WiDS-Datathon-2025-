import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, Input
from tensorflow.keras.regularizers import l1_l2
import tensorflow.keras.backend as K
from xgboost import XGBRegressor
from sklearn.linear_model import Lasso, Ridge

def rmse_loss(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_true - y_pred)))

ridge_alpha = np.float64(5963.623316594637)
lasso_alpha = 0.06866488450042998

def neural_network(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(4096, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(2048, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(1024, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01)),
        BatchNormalization(),
        Dropout(0.2),
        Dense(1, activation='linear')
    ])
    optimizer = Adam(learning_rate=0.0001)

    model.compile(optimizer=optimizer, loss=rmse_loss, metrics=[rmse_loss])
    return model


def ridge_model():
    ridge_model = Ridge(alpha=ridge_alpha, max_iter=4000, random_state=42)

    return ridge_model

def lasso_model():
    lasso_model = Lasso(alpha=lasso_alpha, max_iter=4000, random_state=42)

    return lasso_model

def xgb_model():
    xgb_model = XGBRegressor(
        subsample=0.6,
        n_estimators=500,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
        eval_metric='rmse'
    )

    return xgb_model