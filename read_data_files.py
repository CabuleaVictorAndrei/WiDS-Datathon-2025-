import os

import numpy as np
import pandas as pd


def convert_matrix_to_long_row(matrix):
    if isinstance(matrix, np.ndarray):
        matrix = pd.DataFrame(matrix)

    upper_triangle = matrix.where(np.triu(np.ones(matrix.shape), k=1).astype(bool))
    unique_correlations = upper_triangle.stack().dropna().unique()

    return pd.DataFrame(unique_correlations).T

def generate_column_headers(matrix):
    rows, cols = matrix.shape
    headers = []
    for i in range(rows):
        for j in range(cols):
            if i < j:
                headers.append(f'{i}throw_{j}thcolumn')
    return headers

def process_folder(source_folder, output_file):
    global headers
    long_rows = []
    for filename in os.listdir(source_folder):
        file_path = os.path.join(source_folder, filename)

        len_id = 12
        if filename[4:4 + len_id][-1] == "_":
            len_id = 11

        if os.path.isfile(file_path) and filename.endswith('.tsv'):
            try:
                matrix = pd.read_csv(file_path, sep='\t', header=None)
                headers = ['participant_id'] + generate_column_headers(matrix)
                long_row = convert_matrix_to_long_row(matrix)
                extracted_id = filename[4:4 + len_id]
                long_row.insert(0, "participant_id", extracted_id)
                long_rows.append(long_row)
            except Exception as e:
                print(f"Error processing file {filename}: {e}")

    out_df = pd.concat(long_rows)
    out_df.columns = headers
    out_df.to_csv(output_file, sep='\t', header=True)
    return out_df

def load_and_merge_data(source_folder, output_file, metadata):
    data = process_folder(source_folder, output_file)
    return pd.merge(data, metadata, on='participant_id', how='outer')

def get_model_predictions(models, X_test):
    return np.mean([model.predict(X_test) for model in models], axis=0)