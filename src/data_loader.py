import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(config):
    columns = ['engine_id', 'time_in_cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    
    train_data = pd.read_csv(config['data_path']['train'], delim_whitespace=True, header=None)
    test_data = pd.read_csv(config['data_path']['test'], delim_whitespace=True, header=None)
    rul_data = pd.read_csv(config['data_path']['rul'], delim_whitespace=True, header=None)
    
    train_data.columns = columns
    test_data.columns = columns
    rul_data.columns = ['RUL']
    
    return train_data, test_data, rul_data

def prepare_features(train_data):
    selected_features = ['sensor_3', 'sensor_2', 'op_setting_3', 'sensor_4', 'sensor_5',
                        'sensor_1', 'sensor_8', 'op_setting_2', 'op_setting_1', 'sensor_7']
    
    X = train_data[selected_features]
    y = train_data['time_in_cycle']
    
    return X, y

def preprocess_data(X, y, config):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['model_params']['test_size'],
        random_state=config['model_params']['random_state']
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def create_sequences(X, y, time_steps):
    X_seq, y_seq = [], []
    for i in range(len(X) - time_steps):
        X_seq.append(X[i:i+time_steps])
        y_seq.append(y[i+time_steps])
    return np.array(X_seq), np.array(y_seq)
