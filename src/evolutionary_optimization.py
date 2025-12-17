from deap import base, creator, tools, algorithms
import random

def setup_ea_toolbox():
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
    toolbox = base.Toolbox()
    
    toolbox.register("lstm_units_1", random.choice, [64, 128, 256, 512])
    toolbox.register("lstm_units_2", random.choice, [32, 64, 128, 256])
    toolbox.register("gru_units", random.choice, [64, 128, 256])
    toolbox.register("dropout_1", random.uniform, 0.1, 0.5)
    toolbox.register("dropout_2", random.uniform, 0.1, 0.5)
    toolbox.register("dropout_3", random.uniform, 0.1, 0.5)
    toolbox.register("dense_units_1", random.choice, [16, 32, 64, 128])
    toolbox.register("dense_units_2", random.choice, [1])
    toolbox.register("learning_rate", random.choice, [0.001, 0.0005, 0.0001, 0.002, 0.0002])
    toolbox.register("epochs", random.choice, [5, 10, 15, 20])
    toolbox.register("batch_size", random.choice, [16, 32, 64, 128])
    
    return toolbox