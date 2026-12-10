import numpy as np
import math            #pour calculer la probabilite d acceptance
import random
import time


def solve(problem, seed, **params):     #params: T initial, cooling rate alpha, num iterations,Tmin ...

    rng = np.random.default_rng(seed)

    start_time = time.time()

    T_init=params.get("T_init",1.0)
    T_min=params.get("T_min",1e-4)
    alpha=params.get("alpha",0.95)
    max_iter=params.get("max_iter",500)
    
    n=problem.features_n    #I have verify the exact attribute or method name once problem.py is here

    while True:
        current_solution=rng.integers(0, 2, size=n)

        if current_solution.sum()!=0 :
            break



    best_solution=current_solution.copy()

    current_solution_fitness=problem.evaluate(current_solution)     #fitness est la fonction objectif min f(x) = α · (1 − ScoreCV(x)) + β · (∑j=1…n xj / n) + γ · Redondance(x)
    evaluations=1                  #combien de fois on a calculer f(x)
    best_fitness=current_solution_fitness

    current_temperature=T_init
    history=[]


    selected_features=None


    #ici je dois initialiser 1ere solution puis evaluer sa fitness puis l entrer dans recuit simule loop 
    #puis retourner la meilleure solution trouvee et enregistrer l historique

    for i in range (max_iter):

        neighbor = current_solution.copy()
        random_feature=rng.integers(0,n)
        if neighbor[random_feature]==1:
            neighbor[random_feature]=0
        
        else:
            neighbor[random_feature]=1

        if neighbor.sum()==0:
            neighbor[random_feature]=1           #filpping it back

        neighbor_fitness=problem.evaluate(neighbor)
        evaluations += 1

        delta = neighbor_fitness - current_solution_fitness

        if delta<=0:
            current_solution=neighbor
            current_solution_fitness = neighbor_fitness
        else :
            if current_temperature>0:
                acceptance_prob=math.exp(-delta/current_temperature)

            if rng.random(0.0,1.0)<acceptance_prob:
                current_solution=neighbor
                current_solution_fitness = neighbor_fitness

         
            
        

        if current_solution_fitness<best_fitness:
            best_fitness=current_solution_fitness
            best_solution=current_solution.copy()
        


        if current_temperature<=T_min:
            break
        

        current_temperature *= alpha

   
    



    exec_time = time.time() - start_time

    return {
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "selected_features": selected_features,
        "history": history,
        "evaluations": evaluations,
        "exec_time": exec_time
    }