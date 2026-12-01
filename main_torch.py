from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression

from read_data_files import *

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import numpy as np

# Define the Neural Network class
class NeuralNetwork(nn.Module):
    def __init__(self, input_dim):
        super(NeuralNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 4096),
            nn.ReLU(),
            nn.BatchNorm1d(4096),
            nn.Dropout(0.3),
            nn.Linear(4096, 2048),
            nn.ReLU(),
            nn.BatchNorm1d(2048),
            nn.Dropout(0.3),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 1)
        )

    def forward(self, x):
        return self.model(x)


# Training loop
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, patience, device):
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    if best_model_state:
        model.load_state_dict(best_model_state)
    return model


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

    import torch
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0))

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


    all_fold_nn = []

    # Data preparation
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    X_train_tensor = torch.tensor(X_train_final, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(X_train_tensor, y_train_tensor)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim = X_train_final.shape[1]
    all_fold_nn = []

    with open("training_log.txt", "a") as log_file:
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
            log_message = f"Training fold {fold + 1}/{k_folds}...\n"
            print(log_message)
            log_file.write(log_message)

            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)

            train_loader = DataLoader(dataset, sampler=train_sampler, batch_size=32)
            val_loader = DataLoader(dataset, sampler=val_sampler, batch_size=32)

            model = NeuralNetwork(input_dim=input_dim).to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)

            model = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=2,
                                patience=80, device=device)

            # Validation predictions
            model.eval()
            val_preds = []
            with torch.no_grad():
                for inputs, _ in val_loader:
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    val_preds.append(outputs.cpu().numpy())
            val_preds = np.concatenate(val_preds)
            val_rmse = np.sqrt(mean_squared_error(y_train_tensor[val_idx].numpy(), val_preds))
            nn_message = f"Fold {fold + 1} - NN Validation RMSE: {val_rmse:.4f}\n"
            print(nn_message)
            log_file.write(nn_message)

            all_fold_nn.append(model)

    # Test predictions
    X_test_tensor = torch.tensor(X_test_final, dtype=torch.float32).to(device)
    fold_preds = []

    for model in all_fold_nn:
        model.eval()
        with torch.no_grad():
            preds = model(X_test_tensor).cpu().numpy()
            fold_preds.append(preds)

    fold_nn_predictions = np.mean(fold_preds, axis=0).flatten()

    test_predictions_nn = test[['participant_id']].copy()
    test_predictions_nn['age'] = fold_nn_predictions
    output_file_nn = base_path_results + 'predicted_ages_only_nn.csv'
    test_predictions_nn.to_csv(output_file_nn, index=False)
    print(f"Neural network predictions saved to {output_file_nn}")