import numpy as np
from functions import *
from dmethods import *

I_VAR = 2
J_VAR = 0

def svenn(f, start_point, first_step, max_num_iter):
    #метод свену для інтервалу
    iteration_counter = 0
    c = start_point #початкова точка
    h = abs(first_step) #початковий крок
    
    f_c = f(c)
    iteration_counter += 1
    
    # Пошук напрямку
    if f(c + h) < f_c: #якщо функція стає меншою в додатньому напрямку, залишаємо його
        pass
    elif f(c - h) < f_c:
        h = -h #якщо ні, то змінюємо на від'ємний
    else:
        return c - h, c + h #змінюємо мінімум

    #робимо інтервал більшим, поки функція не почне зростати (отже мінімум був пройдений)
    a = c
    b = c + h

    while iteration_counter < max_num_iter: #
        b_next = b + h
        if f(b_next) >= f(b): #якщо функція вже почала зростати, повераємо знайдений інтервал
            return min(a, b_next), max(a, b_next)
        a = b #якщо функція ще спадає, змінюємо межі ітнвервалу
        b = b_next
        h *= 2
        iteration_counter += 1
        
    return min(a, b), max(a, b)



def cauchy_method(func, start_point, epsilon, method_idx):
    x_current = np.array(start_point, dtype = float)
    max_iter_main = 100
    max_iter_1d = 100
    h_alpha = 0.1 # Початковий крок для 1D пошуку
    
    #масиви для збереження пошуку для графіків
    trajectory_x = [x_current]
    trajectory_f = [func(x_current)]
    
    print("\nSteepest Descent Optimization Process")
    print(f"{'k':<5} | {'h_k (step)':<15} | {'f(x_k)':<15} | {'x_k vector'}")

    for k in range(max_iter_main):
        grad = func_gradient(x_current) #обчислення градієнту в поточній точці
        grad_norm = np.linalg.norm(grad) #норма градієнта
        
        #якщо градієнт вже майже дорвінює нулю, мінімум вже був знайдений
        if grad_norm < 1e-8:
            break

        #визначення напрямку антиградієнту
        direction = -grad

        def phi(alpha):
            return func(x_current + alpha * direction)
        
        optimal_alpha = 0
        
        if method_idx == 4: #метод адаптації, без свену так як він не потребує
             optimal_alpha = adaption(phi, h_alpha, 0.0, epsilon/10, max_iter_1d)
        else:
            #в інших випадках, спочатку свенн
            alpha_a, alpha_b = svenn(phi, 0.0, h_alpha, max_iter_1d)
            
            if method_idx == 1: #метод золотого перетину
                optimal_alpha = golden_section(phi, epsilon/10, max_iter_1d, alpha_a, alpha_b)
            elif method_idx == 3: #метод дихотомії
                optimal_alpha = dichotomy(phi, alpha_a, alpha_b, epsilon/10, max_iter_1d)
            elif method_idx == 2: #метод ділення інтервалу навпіл
                optimal_alpha = bisection(phi, alpha_a, alpha_b, epsilon/10, max_iter_1d)
            else:
                optimal_alpha = 0.01

        #евклідова норма зміни вектора х
        step_vector = optimal_alpha * direction
        h_k = np.linalg.norm(step_vector) #норма вектора зміщення
        #перехід до нової точки
        x_next = x_current + step_vector
        f_next = func(x_next)

        print(f"{k + 1:<5} | {h_k:<15.6f} | {f_next:<15.6f} | {x_next}")
        
        trajectory_x.append(x_next) #збереження даних для графіку
        trajectory_f.append(f_next)
        
        #якщо крок менший за епсілон, запинка
        if h_k < epsilon:
            break
            
        x_current = x_next

    return np.array(trajectory_x), np.array(trajectory_f)



def fletcher_polak_method(func, start_point, epsilon, method_1d_idx, cg_type = "FR"):
    x_current = np.array(start_point, dtype = float) #поточка точка
    max_iter = 100
    h_alpha = 0.5 #початковий крок
    
    #масиви для збереження пошуку для графіків
    trajectory_x = [x_current] 
    trajectory_f = [func(x_current)]

    grad = func_gradient(x_current) #обчислення градієнту в поточній точці
    direction = -grad  #антиградієнт для першої ітерації
    prev_grad = grad 
    
    print(f"\n{cg_type} Method Optimization Process")
    print(f"{'k':<5} | {'h_k (step)':<15} | {'f(x_k)':<15} | {'x_k vector'}")

    for k in range(max_iter):
        if np.linalg.norm(grad) < 1e-8: #якщо градієнт вже майже дорвінює нулю, мінімум вже був знайдений
            break

        def phi(alpha): #функція для представлення цільової функції вздовж лінії пошуку
            return func(x_current + alpha * direction)

        optimal_alpha = 0.0
        try:
            if method_1d_idx == 4: #метод адаптації, без свену так як він не потребує
                optimal_alpha = adaption(phi, h_alpha, 0.0, epsilon/100, 50)
            else:
                #в інших випадках, спочатку свенн
                alpha_a, alpha_b = svenn(phi, 0.0, h_alpha, 50)
                if method_1d_idx == 1: #метод дихотомії
                    optimal_alpha = dichotomy(phi, alpha_a, alpha_b, epsilon/100, 50)
                elif method_1d_idx == 2: #метод ділення інтервалу навпіл
                    optimal_alpha = bisection(phi, alpha_a, alpha_b, epsilon/100, 50)
                elif method_1d_idx == 3: #метод золотого перетину
                    optimal_alpha = golden_section(phi, epsilon/100, 50, alpha_a, alpha_b)
        except Exception as e:
            optimal_alpha = 0.01

        step_vector = optimal_alpha * direction #вектор зміщення
        h_k = np.linalg.norm(step_vector) #довжина кроку
        x_next = x_current + step_vector #нова точка
        f_next = func(x_next) #значення функції в точці
        
        trajectory_x.append(x_next) #збереєення історії для графіків
        trajectory_f.append(f_next)
        
        print(f"{k+1:<5} | {h_k:<15.6f} | {f_next:<15.6f} | {x_next}")

        if h_k < epsilon: #якщо крок менший за похибку, мінімум знайдений
            break

        new_grad = func_gradient(x_next) #градієнт в новій точці
        
        #так як метод краще працює, коли напрямок скидати до антигрідаєнта, скидаємо
        if (k + 1) % len(x_current) == 0:
            beta = 0
        else: 
            numerator = 0
            denominator = np.dot(prev_grad, prev_grad) #чисельник
            if denominator == 0:
                beta = 0
            else:
                if cg_type == "FR":
                    numerator = np.dot(new_grad, new_grad)
                else:  # PR
                    numerator = np.dot(new_grad, new_grad - prev_grad)
                beta = numerator / denominator
                if cg_type == "PR":
                    beta = max(0, beta)

        direction = -new_grad + beta * direction #новий напрямок пошуку
        
        x_current = x_next #нова точка
        prev_grad = new_grad #нове значення в точці
        grad = new_grad #кут нахилу

    return np.array(trajectory_x), np.array(trajectory_f)




def func_gradient(x):
    #обчислення градієнту 
    df_dx1 = 2 * (x[0] - I_VAR)
    df_dx2 = 2 * (x[1] - J_VAR)
    return np.array([df_dx1, df_dx2]) #поертаємо вектор градієнта (два значення, початок і конець вектор)

def func_hessian(x):
    return np.array([[2.0, 0.0], 
                    [0.0, 2.0]])
def newton_method(func, start_point, epsilon, method_1d_idx):
    x_current = np.array(start_point, dtype = float)
    max_iter = 100
    h_alpha = 0.5
    
    trajectory_x = [x_current] #масиви для збереження пошуку для графіків
    trajectory_f = [func_calculate1(x_current)]
    
    print(f"\nNewton's Method Optimization Process")
    print(f"{'k':<5} | {'h_k (step)':<15} | {'f(x_k)':<15} | {'x_k vector'}")

    for k in range(max_iter):
        grad = func_gradient(x_current) #обчислення вектору градієнта - нахилу 
        if np.linalg.norm(grad) < 1e-8: #перевірка умови зупинки - якщо норма градієнту менша за похибку, то мінімум був знайдений
            break
            
        hess = func_hessian(x_current) #знахожимо другу похідну методом Гессе - кривизну
        
        try: #обчислюємо напрямок, для цього
            hess_inv = np.linalg.inv(hess) #знаходимо обернену матрицію Гессе
            direction = -np.dot(hess_inv, grad)
        except np.linalg.LinAlgError:
            #якщо кривизнеа дорівнює нулю, то виводимо помилку і міняємо напрямок на протилежний
            print("Hessian is singular. Using gradient descent step.")
            direction = -grad

        def phi(alpha): #одновимірний пошук для знаходження кроку 
            return func(x_current + alpha * direction)

        optimal_alpha = 0.0
        try:
            if method_1d_idx == 4: #метод адаптації, без свену так як він не потребує
                optimal_alpha = adaption(phi, h_alpha, 0.0, epsilon/100, 50)
            else:
                alpha_a, alpha_b = svenn(phi, 0.0, h_alpha, 50)
                if method_1d_idx == 3: #метод дихотомії
                    optimal_alpha = dichotomy(phi, alpha_a, alpha_b, epsilon/100, 50)
                elif method_1d_idx == 2: #метод ділення інтервалу навпіл
                    optimal_alpha = bisection(phi, alpha_a, alpha_b, epsilon/100, 50)
                elif method_1d_idx == 1: #метод золотого перетину
                    optimal_alpha = golden_section(phi, epsilon/100, 50, alpha_a, alpha_b)
                if optimal_alpha < 1e-6: #якщо модифікований крок не спрацював, використовуємо класичний - 1
                    optimal_alpha = 1.0
        except:
            optimal_alpha = 1.0 

        #оновлення поточної точки
        step_vector = optimal_alpha * direction
        h_k = np.linalg.norm(step_vector)
        x_next = x_current + step_vector
        f_next = func(x_next)
        
        trajectory_x.append(x_next) #масиви для збереження пошуку для графіків
        trajectory_f.append(f_next)

        print(f"{k+1:<5} | {h_k:<15.6f} | {f_next:<15.6f} | {x_next}")

        if h_k < epsilon: #також зупинка, коли крок менший за похибку
            break
        
        x_current = x_next #оновлення поточної точки

    return np.array(trajectory_x), np.array(trajectory_f)




def search(func, base_point, step_size): #додаткова функція для перевірки значень по координатам
    x = np.array(base_point)
    n = len(x)
    
    for i in range(n): #кроки та обчислення по координатам
        f_current = func(x)
        
        x[i] += step_size #крок по координаті
        f_plus = func(x) #обчислення значення функції
        
        if f_plus < f_current: #якщо значення функції зменшилось, запам'ятовуємо цей крок
            continue 
            
        x[i] -= 2 * step_size #якщо крок вперед не був успішний, робимо назад
        f_minus = func(x) #обчислюємо значення функції
        
        if f_minus < f_current: #якшо крок назад успішний, запам'ятовуємо
            continue 
            
        x[i] += step_size #якщо ні вперед, ні нізад не зменшили значення, то координата приймає початкове значення знову        
    return x
def hooke_jeeves(func, start_point, start_step, epsilon, max_iter = 100): #основна функція методу
    x_current = np.array(start_point, dtype=float)
    x_next = x_current.copy() #копія поточної точки
    step = start_step
    trajectory_x = [x_current]
    trajectory_f = [func(x_current)]
    print(f"Hooke-Jeeves Optimization Process")
    print(f"{'k':<5} | {'Step size':<15} | {'f(x_k)':<15} | {'x_k vector'}")

    for k in range(max_iter):
        x_new = search(func, x_next, step) #алгоритм допоміжої функції для поточної точки
        
        f_new = func(x_new) #обчислення значення
        f_current = func(x_current)
        
        if f_new < f_current: #якщо знайдена точка, з допоміжного, менша за поточну, то збергіаємо напрямок і рухаємося далі по ньому
            x_next = x_new + (x_new - x_current) #робимо крок більшим           
            x_current = x_new #оновлення початкової точки на нову
            trajectory_x.append(x_current)
            trajectory_f.append(f_new)
            print(f"{k+1:<5} | {step:<15.6f} | {f_current:<15.6f} | {x_current}")
            
        else: #якщо значення функції не зменшилось в новій точці
            if step < epsilon: #якщо крок менший за похибку
                break
            step /= 2 #ділимо крок на два, і пробуємо ще раз
            print(f"{k+1:<5} | {step:<15.6f} | {'Step Reduced':<15} | {x_current}")
            trajectory_x.append(x_current)
            trajectory_f.append(f_current)
            x_next = x_current

        if step < epsilon:
            break
    return np.array(trajectory_x), np.array(trajectory_f)

def nelder_method(func, start_point, step, epsilon, max_iter = 100):
    alpha = 1.0  #відображення
    gamma = 2.0  #розтягнення
    rho = 0.5    #стиснення
    sigma = 0.5  #глобальне стиснення

    x0 = np.array(start_point, dtype = float)
    n = len(x0)
    #так як метод використовує багатогранник, потрібно скласти симплекс (геометрична фігура)
    simplex = [x0] #вершини многогутника
    for i in range(n):
        x = x0.copy()
        x[i] += step
        simplex.append(x)
    
    simplex = np.array(simplex)
    
    trajectory_x = [x0]
    trajectory_f = [func(x0)]

    print(f"\nNelder-Mead Optimization Process")
    print(f"{'k':<5} | {'Best f(x)':<15} | {'Action':<15} | {'Best Point'}")

    for k in range(max_iter):
        indices = np.argsort([func(x) for x in simplex])
        simplex = simplex[indices]
        
        best = simplex[0] #сортування вершин за значення функції в них
        good = simplex[-2]
        worst = simplex[-1]
        
        f_best = func(best)
        f_worst = func(worst)

        trajectory_x.append(best)
        trajectory_f.append(f_best)

        if np.linalg.norm(worst - best) < epsilon: #перевіряємо збіжність
            break

        action = ""

        centroid = np.mean(simplex[:-1], axis = 0) #залишаємо усі точки, окрім найгіршої
        reflected = centroid + alpha * (centroid - worst) #відображення
        f_reflected = func(reflected)

        if f_best <= f_reflected < func(good):
            simplex[-1] = reflected
            action = "Reflection"
        
        elif f_reflected < f_best: #розтягуємо фігуру
            expanded = centroid + gamma * (reflected - centroid)
            if func(expanded) < f_reflected:
                simplex[-1] = expanded
                action = "Expansion"
            else:
                simplex[-1] = reflected
                action = "Reflection"
        
        else: #стискаємо фігуру
            if f_reflected < f_worst:
                contracted = centroid + rho * (reflected - centroid)
                if func(contracted) < f_reflected:
                    simplex[-1] = contracted
                    action = "Contraction Out"
                else:
                    action = "Shrink"
            else:
                contracted = centroid + rho * (worst - centroid)
                if func(contracted) < f_worst:
                    simplex[-1] = contracted
                    action = "Contraction In"
                else:
                    action = "Shrink"

            if action == "Shrink":
                for i in range(1, len(simplex)):
                    simplex[i] = best + sigma * (simplex[i] - best)

        print(f"{k+1:<5} | {f_best:<15.6f} | {action:<15} | {best}")

    return np.array(trajectory_x), np.array(trajectory_f)