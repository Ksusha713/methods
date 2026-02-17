from functions import *
from methods import *
from tkinter import messagebox
from tkinter import *
from tkinter import ttk
from docx import Document
from openpyxl import *
from openpyxl.styles import Font, Alignment
import os
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

COLOR_BG_MAIN = "#F5FFE0"    # Основний фон (світло-зелений)
COLOR_BTN_ACTION = "#E0FFEA" # Кнопки дії (м'ятний)
COLOR_HEADER = "#EAE0FF"     # Заголовки (бузковий)
COLOR_BTN_EXTRA = "#FFE0F5"  # Додаткові кнопки (рожевий)
COLOR_BTN_ACTIVE = "#FC9AE4"
root = Tk()
root.title("Minimierung")
root.minsize(900, 700) #розмір вікна

FUNCTIONS_MAP = {
    '1': func_calculate1,
    '2': func_calculate2,
    '3': func_calculate3,
    '4': func_calculate4,
    '5': func_calculate5,
    '6': func_calculate6,
    '7': func_calculate7,
    '8': func_calculate8
}

FUNCTIONS_LABELS = {
    '1': 'f(x) = [12 + x1² + (1 + x2²)/x1² + ((x1*x2)² + 100)/(x1*x2)⁴] / 10',
    '2': 'f(x) = (x1 - x2)² + (x1 + x2 - 10)² / 9',
    '3': 'f(x) = 5 * (x2 - 4x1³ + 3x1)² + (x1 + 1)²',
    '4': 'f(x) = 5 * (x2 - 4x1³ + 3x1)² + (x1 - 1)²',
    '5': 'f(x) = 100 * (x2 - x1³ + x1)² + (x1 - 1)²',
    '6': 'f(x) = (0.01 * (x1 - 3))² - (x2 - x1) + exp(20 * (x2 - x1))',
    '7': 'f(x) = 100 * (x2 - x1²)² + (1 - x1)²', # Rosenbrock Function
    '8': 'f(x) = (x1 - 4)² + (x2 - 4)²'            # Simple Paraboloid
}

def cauchy_wrapper(func, x0, eps, oned_idx):
    return cauchy_method(func, x0, eps, oned_idx)

def fletcher_fr_wrapper(func, x0, eps, oned_idx):
    return fletcher_polak_method(func, x0, eps, oned_idx, cg_type="FR")

def fletcher_pr_wrapper(func, x0, eps, oned_idx):
    return fletcher_polak_method(func, x0, eps, oned_idx, cg_type="PR")

def newton_wrapper(func, x0, eps, oned_idx):
    return newton_method(func, x0, eps, oned_idx)

def nelder_wrapper(func, x0, eps, oned_idx):
    step = 0.5
    return nelder_method(func, x0, step, eps)

def hooke_wrapper(func, x0, eps, oned_idx):
    step = 0.5
    return hooke_jeeves(func, x0, step, eps)

METHODS_MAP = {
    'Cauchy Verfahren': cauchy_method,
    'Fletcher-Reeves-Verfahren': fletcher_polak_method,
    'Polak-Ribier-Verfahren': fletcher_polak_method,
    'Newtons Verfahren': newton_method,
    'Nelder-Mead-Verfahren': nelder_method,
    'Hooke-Jeeves-Verfahren': hooke_jeeves
}

ONED_MAP = {
    'Goldener Schnitt': 1,
    'Intervallhalbierung': 2,
    'Dichotomie': 3,
    'Schrittanpassung': 4
}

def solve_optimization():
    display_text.config(state = "normal") #видаєямо попередні дані з фрейму показу результатів
    display_text.delete('1.0', END)
    
    f_key = choose_func.get() #зчитуємо номер обраної функції
    method_name = choose_method.get() #зчитуємо метод мінімізації
    oned_name = choose_dmethod.get() #зчитуємо метод одновимірного пошуку
    
    try:
        target_func = FUNCTIONS_MAP[f_key] #отримуємо функції з мап
        readable_function = FUNCTIONS_LABELS.get(f_key, f_key)
        optimizer = METHODS_MAP[method_name]
        oned_method = ONED_MAP[oned_name]
        
        x0 = [-1.0, -1.0] #початкова точка
        eps = 0.001
        
        display_text.insert(END, f"Funktion: {readable_function}\nVerfahren: {method_name}\n") #вивод назви функції та методу
        display_text.insert(END, "-"*40 + "\n")
        
        #обчислення мінімізаціх
        traj_x, traj_f = optimizer(target_func, x0, eps, oned_method)
        iteration_count = len(traj_f)
        limit_reached = iteration_count >= 100
        if limit_reached:
            display_text.tag_configure("warning", foreground="red", font="Helvetica 12 bold")
            display_text.insert(END, "WARNUNG: Maximale Iterationszahl (100) überschritten!\n", "warning")
            display_text.insert(END, "Das Verfahren konnte nicht minimiert werden.\n")
            # Optional: Show a popup


        #вивід результатів у вигляді таблиці 
        display_text.insert(END, f"{'k':<4} | {'Wert f':<14} | {'Punkt x1':<12} | {'Punkt x2':<12}\n")
        for i, (x, f_val) in enumerate(zip(traj_x, traj_f)):
            x1, x2 = x[0], x[1]
            line = f"{i:<4} | {f_val:<14.4f} | {x1:<12.4f} | {x2:<12.4f}\n"
            display_text.insert(END, line)
            
        display_text.insert(END, "-"*40 + "\n")
        display_text.insert(END, f"Minimumf(a*): {traj_f[-1]:.5f}\n")
        display_text.insert(END, f"Punkt х*: {traj_x[-1]}\n")
        display_text.insert(END, f"Anzahl der Iterationen: {len(traj_f)}\n")
        
        #побудова графіку в правій частині фікна
        draw_graph(traj_x, target_func)
        
    except Exception as e:
        messagebox.showerror("Error", str(e))
        print(e)
    
    display_text.config(state = "disabled") #після виводу результатів, не можна вводити нічогго в те поле

def draw_graph(traj_x, func):
    for widget in graphic_container.winfo_children(): #очищення попереднього графіку
        widget.destroy()

    fig = Figure(figsize=(6, 5), dpi=100)
    ax = fig.add_subplot(111)
    
    #межі графіку 
    traj_x = np.array(traj_x)
    x_vals = traj_x[:, 0]
    y_vals = traj_x[:, 1]
    #межі
    a1, b1 = -3, 3
    a2, b2 = -3, 3
    
    #створення сітки для рівнів
    X = np.linspace(a1, b1, 100)
    Y = np.linspace(a2, b2, 100)
    X, Y = np.meshgrid(X, Y)
    
    #обчислення значень на сітці рівнів
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i,j] = func([X[i,j], Y[i,j]])
            
    ax.contour(X, Y, Z, levels = 25) #ізоліній функції - показують де значення функцій в першій та другій точках однакові

    ax.plot(x_vals, y_vals, 'r-o', linewidth = 1.5, markersize = 4, label = 'Flugbahn')
    ax.plot(x_vals[0], y_vals[0], 'go', markersize = 8, label = 'Ausgangspunkt')
    ax.plot(x_vals[-1], y_vals[-1], 'b*', markersize = 12, label = 'Minimum')
 
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend()
    ax.grid(True, linestyle = "--", alpha = 0.5)

    canvas = FigureCanvasTkAgg(fig, master = graphic_container)
    canvas.draw()
    canvas.get_tk_widget().pack(fill = "both", expand = True)



#головний каркас, де будуть знаходитися всі інші елементи застосунку, має висоту і ширину 800, також колір
frame = Frame(root, bg = COLOR_BG_MAIN, bd = 3, relief = "raised", height = 700, width = 900)
frame.pack(padx = 10, pady = 10)
frame.pack_propagate(False)

#заголовок застосунку з налаштуванням шрифту 
title = Label(frame, text = "Minimierung mehrdimensionaler unimodaler Funktionen", font = 'Helvetica 18 bold', bg = COLOR_HEADER)
title.pack(pady = 10)

#каркас, в якому будуть знаходитися головні кнопки та вибірки - вибір потрібної таблиці та вибір дії
buttons_frame = Frame(frame, bd = 3, bg = COLOR_BTN_ACTION, relief = "groove", height = 80, width = 800)
buttons_frame.pack(padx = 5, pady = 30)
buttons_frame.pack_propagate(False)

#Вибір таблиці
#таблиця обирається в віджеті комбобокс - список
choose_func = ttk.Combobox(buttons_frame, width = 15, font = 'Heltivica 12 bold')
#усі існуючі таблиці для вибору
choose_func['values'] = ('1', '2', '3', '4', '5', '6', '7', '8')
choose_func.current(0) #таблиця, що буде відоюражатися, коли застосунок тільки запущений - усі таблиця
choose_func.grid(row = 0, column = 0, padx = (10, 5), pady = 15) #віджети будуть займати позиції в сітці, бо так легше їми навігувати, тому використовується grid

#Вибір дії
#дія також обирається в віджеті комбобокс - список
choose_dmethod = ttk.Combobox(buttons_frame, width = 18, font = 'Heltivica 12 bold')
choose_dmethod['values'] = ('Goldener Schnitt', 'Intervallhalbierung', 'Dichotomie', 'Schrittanpassung') #всі можливі дії над таблицями
choose_dmethod.current(0) #приобрана дія перша у списку
choose_dmethod.grid(row = 0, column = 2, padx = (50, 5))

choose_method = ttk.Combobox(buttons_frame, width = 20, font = 'Heltivica 12 bold')
choose_method['values'] = ('Cauchy Verfahren', 'Fletcher-Reeves-Verfahren', 'Polak-Ribier-Verfahren', 'Newtons Verfahren', 'Nelder-Mead-Verfahren', 'Hooke-Jeeves-Verfahren')
choose_method.current(0) #приобрана дія перша у списку
choose_method.grid(row = 0, column = 3, padx = (50, 5))

#кнопка, що посилає обрані дані - таблицю та дію - до функцію, що далі буде виконувати цей запит. також змінює колір при наведенні на неї курсором та має лямбду для поєднання із функцією
solve_button = Button(buttons_frame, text = "Minimiere die Funktion", command = lambda: solve_optimization(), activebackground = COLOR_BTN_ACTIVE, bg = COLOR_BTN_EXTRA, cursor = "heart", font = "Helvetica 12 bold", width = 18, justify = "center", pady = 2)
solve_button.grid(row = 0, column = 4, padx = (5, 10))

#Демонстрування таблиць
#каркас для відображення таблиці - займає половину екрану, бо справа буде ще одний додатковий віджет
display_frame = Frame(frame, bd = 3, bg = "white", relief = "groove", height = 400, width = 440)
display_frame.pack(side = "left", padx = 5, pady = 0)
display_frame.pack_propagate(False) #допомогає віджету не стискатися, навіть без наявності будь-яких даних в ньому, зберігає свої розміри

#лейбл віджету для демонстрування таблиці
display_label = Label(display_frame, text = "Ergebnisse", font = 'Helvetica 18 bold', bg = COLOR_HEADER)
display_label.pack(pady = 5)

#каркас всередені минулого для відображення скролбарів. вони потрібні для прокрутки даних, коли їм не вистачає місця для повного відображення всередині віджету
text_container = Frame(display_frame)
text_container.pack(fill = "both", expand = True, padx = 5, pady = 5) #заповнює весь простір (вдовжину, або висоту)
#створює вертикальний скролбар
text_scroll_y = Scrollbar(text_container, orient = "vertical")
text_scroll_x = Scrollbar(text_container, orient = "horizontal")#горизонтальний скролбар

#велике текстове поле, куди і будуть додані таблиці для їх відображення
display_text = Text(text_container, font = 'Helvetica 12', wrap = "none", yscrollcommand = text_scroll_y.set, xscrollcommand = text_scroll_x.set)

#додавання команди безпосереднього прокручування тексту за допомгги створених скробарів
text_scroll_y.config(command = display_text.yview)
text_scroll_x.config(command = display_text.xview)

display_text.grid(row = 0, column = 0, sticky = "nsew")
text_scroll_y.grid(row = 0, column = 1, sticky = "ns") #скролбар позиціонується справа від тексту
text_scroll_x.grid(row = 1, column = 0, sticky = "ew") #скролбар позиціонується знизу від тексту
text_container.grid_rowconfigure(0, weight = 1) #якщо вікно розширюється, то скролбари не змінють свій розмір
text_container.grid_columnconfigure(0, weight = 1)

display_text.config(state = "disabled") #унеможливлює радегування тексту в цьому полі

#Панель вводу
#каркас для відображення панелі вводу - де будуть змінюватися дані
graphic_frame = Frame(frame, bd = 3, bg = "white", relief = "groove", height = 400, width = 440)
graphic_frame.pack(side = "right",  padx = (0, 5), pady = 0)
graphic_frame.pack_propagate(False)

#заголовок панелі
graphic_label = Label(graphic_frame, text = "Grafik", font = 'Helvetica 18 bold', bg = COLOR_HEADER)
graphic_label.pack(pady = (5, 2))

#внутрішній каркас - саме для панелі вводу, без заголовку
graphic_container = Frame(graphic_frame, bd = 3, bg = "white", relief = "groove")
graphic_container.pack(fill = "both", expand = True, padx = 5, pady = 0)

#створення поля вводу для користувача, де він зможе ввести потрібний текст, дані
enter_text = Text(graphic_container, font = 'Helvetica 9', height = 10)
enter_text.pack(side = "top")

def closing():
    root.destroy()

root.protocol("WM_DELETE_WINDOW", closing)
root.mainloop()

