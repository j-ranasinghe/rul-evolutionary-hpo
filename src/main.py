import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

def main():
    # Load and prepare data
    train_data, test_data, rul_data = load_data(config)
    X, y = prepare_features(train_data)
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = preprocess_data(X, y, config)
    
    # Create sequences
    X_train_seq, y_train_seq = create_sequences(
        X_train_scaled, y_train.values, 
        config['model_params']['time_steps']
    )
    X_test_seq, y_test_seq = create_sequences(
        X_test_scaled, y_test.values, 
        config['model_params']['time_steps']
    )
    
    # Setup EA toolbox
    toolbox = setup_ea_toolbox()
    
    # Run optimization
    population = toolbox.population(n=config['ea_params']['population_size'])
    result_population, _ = algorithms.eaSimple(
        population, toolbox,
        cxpb=config['ea_params']['cxpb'],
        mutpb=config['ea_params']['mutpb'],
        ngen=config['ea_params']['generations']
    )
    
    # Get best parameters
    best_individual = tools.selBest(result_population, k=1)[0]
    
    # Create and train model with best parameters
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    best_params = {
        'lstm_units_1': int(best_individual[0]),
        'lstm_units_2': int(best_individual[1]),
        'gru_units': int(best_individual[2]),
        'dropout_1': float(best_individual[3]),
        'dropout_2': float(best_individual[4]),
        'dropout_3': float(best_individual[5]),
        'dense_units_1': int(best_individual[6]),
        'dense_units_2': int(best_individual[7]),
        'learning_rate': float(best_individual[8]),
        'epochs': int(best_individual[9]),
        'batch_size': int(best_individual[10])
    }
    
    model = create_model(input_shape, best_params)
    
    # Train and evaluate
    history = model.fit(
        X_train_seq, y_train_seq,
        validation_split=config['model_params']['validation_split'],
        epochs=best_params['epochs'],
        batch_size=best_params['batch_size'],
        verbose=1
    )
    
    # Evaluate model
    y_pred = model.predict(X_test_seq)
    mae = mean_absolute_error(y_test_seq, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_seq, y_pred))
    
    print(f"Final Model Evaluation:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

if __name__ == "__main__":
    main()