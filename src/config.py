# config.py
config = {
    'data_path': {
        'train': '/content/drive/MyDrive/NASA/data/train_FD001.txt',
        'test': '/content/drive/MyDrive/NASA/data/test_FD001.txt',
        'rul': '/content/drive/MyDrive/NASA/data/RUL_FD001.txt'
    },
    'model_params': {
        'time_steps': 30,
        'validation_split': 0.2,
        'test_size': 0.2,
        'random_state': 42
    },
    'ea_params': {
        'population_size': 15,
        'generations': 10,
        'cxpb': 0.5,
        'mutpb': 0.2,
        'tournsize': 3
    }
}
