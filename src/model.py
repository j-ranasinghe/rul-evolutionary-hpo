import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
from tensorflow.keras.optimizers import Adam

def create_model(input_shape, params):
    model = Sequential([
        LSTM(params['lstm_units_1'], activation='relu', return_sequences=True, input_shape=input_shape),
        Dropout(params['dropout_1']),
        GRU(params['gru_units'], activation='relu', return_sequences=True),
        Dropout(params['dropout_2']),
        LSTM(params['lstm_units_2'], activation='relu'),
        Dropout(params['dropout_3']),
        Dense(params['dense_units_1'], activation='relu'),
        Dense(params['dense_units_2'])
    ])
    
    optimizer = Adam(learning_rate=params['learning_rate'])
    model.compile(optimizer=optimizer, loss='huber', metrics=['mae'])
    
    return model