import numpy as np
import math            #pour calculer la probabilite d acceptance
import random
import time


def solve(problem, seed, **params):     #params: T initial, cooling rate alpha, num iterations,Tmin ...

    rng = np.random.default_rng(seed)

    current_solution=None
    best_solution=None

    current_solution_fitness=None             #fitness est la fonction objectif min f(x) = α · (1 − ScoreCV(x)) + β · (∑j=1…n xj / n) + γ · Redondance(x)
    best_fitness=None

    current_temperature=None
    history=[]

    evaluations=0                  #combien de fois on a calculer f(x)

    selected_features=None

    start_time = time.time()

    #ici je dois initialiser 1ere solution puis evaluer sa fitness puis l entrer dans recuit simule loop 
    #puis retourner la meilleure solution trouvee et enregistrer l historique

    exec_time = time.time() - start_time

    return {
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "selected_features": selected_features,
        "history": history,
        "evaluations": evaluations,
        "exec_time": exec_time
    }