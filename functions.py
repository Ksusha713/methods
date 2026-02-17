import numpy as np
EPS = 1e-10
def func_calculate1(x):
    func = (12 + x[0]**2 + (1 + x[1]**2)/(x[0]**2) + ((x[0]*x[1])**2 + 100)/((x[0]*x[1]))**4 + EPS)/10
    return func

def func_calculate2(x):
    func = (x[0]-x[1])**2 + (x[0]+x[1]-10)**2 / 9
    return func

def func_calculate3(x):
    func = 5*(x[1] - 4*x[0]**3 + 3 * x[0])**2 + (x[0] + 1)**2
    return func

def func_calculate4(x):
    func = 5*(x[1] - 4*x[0])**3 + 3*x[0]**2 + (x[0] - 1)**2
    return func

def func_calculate5(x):
    func = 100 * (x[1] - x[0]**3 + x[0])**2 + (x[0] - 1)**2
    return func

def func_calculate6(x):
    func = (0.01 * ((x[0] - 3))**2 - (x[1] - x[0])) + np.exp(20*(x[1] - x[0])) 
    return func

def func_calculate7(x):
    func = 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    return func

def func_calculate8(x):
    func = (x[0] - 4)**2 + (x[1] - 4)**2
    return func