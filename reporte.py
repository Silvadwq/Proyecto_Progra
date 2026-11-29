"""
Hecho por:
Diego Yael Silva Medina A01649786
Martin Alejandro Mosquera Montufar A01985797
Jose Manuel Ramirez Viveros A01649926

"""

#Importamos las librerias
import csv
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


#PROCESAMIENTO DE DATOS:
#Cargar_datos no recibe ningún argumento sin embargo, toma la base de datos transformada a csv y mediante un for y un csv reader devuelve la base de datos convertidad en una matriz.
def cargar_datos():#Cargamos la base de datos
    errores = 0
    Base_de_Datos = []#Creamos la matriz donde se guardaran los datos
    with open("trafico_5_cruces_2024Q1.csv", mode='r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                datos = [
                    int(row['hora']),
                    int(row['dia_semana']),
                    row['cruce']    ,
                    int(row['vehiculos']),
                    float(row['velocidad_prom']),
                    int(row['accidentes']),
                    float(row['precipitacion_mm']),
                    float(row['visibilidad_km']),
                    str(row['clima']),
                    ]
                Base_de_Datos.append(datos)
            except (ValueError, KeyError):
                 errores += 1
    if errores > 0:
        print(f"Se omitieron {errores} filas con datos invalidos.")
    return Base_de_Datos
               

################################Menu#####################
#La función menú no tiene ningún parametro, sin embargo cuando es llamada despliega el menú con las distintas opciones del programa, recibe la opción escogido y la devuelve al main.
#No acepta ningun número que no se halle dentro de las opciones.
def menu():
    print("""
====================================================
|                       MENÚ                       |
====================================================
|                                                  |
|  1.  Informe actual (alertas y graficas)         |
|  2.  Prediccion: hora actual y 2 siguientes      |
|  3.  Registrar una observacion (ej. accidente)   |
|  4.  Salir                                       |
|                                                  |
====================================================""")

    opcion = input("Elige una opcion (1-4): \n").strip()

    #Si la función recibe algún dato invalido encierra al usuario en un bucle.
    while opcion not in ["1", "2", "3", "4"]:
        opcion = input("Opcion invalida, escribe un numero del 1 al 4: ").strip()
    return opcion

#Función encargada de armar la pantalla de bienvenida, su única función es que al ser llamada imprime una interfaz de bienvenida agradeble.
def inicio_sistema():
    print("""
====================================================
|                                                  |
|                  V I A L E R T                   |
|        Simulador de apoyo para semaforos         |
|                                                  |
====================================================

QUE HACE
  Compara la situacion actual de un cruce contra lo
  que es normal ahi a esa hora, y recomienda si el
  semaforo debe seguir igual o cambiar sus tiempos.

TU PAPEL
  Eres el operador del cruce. El programa te pide la
  lectura actual y tu se la das.

QUE TE VA A PREGUNTAR
  - Visibilidad en km
  - Lluvia en mm
  - Coches que pasan por hora
  - Velocidad promedio en km/h
  - Cruce y clima

  Si no conoces un dato, guiate con las tablas de
  referencia que aparecen antes de cada pregunta.

====================================================""")


def despedida():
    """Muestra la pantalla de despedida al cerrar el programa. No recibe parametros."""

    print("""
====================================================
|                                                  |
|                 PROGRAMA CERRADO                 |
|                Maneje con cuidado                |
|                                                  |
====================================================""")

#Esta función permite que no todo se ejecute de golpe y se vuelve un caos en la terminal.
#No recibe ningún parámetro.  
def pausa():#Funcion para que el usuario presione enter y vuelva al menu
    input("\nPresiona Enter para volver al menu...")

def mostrar_opciones(lista):#Muestra las opciones de valores como el clima y los cruces
    for i in range(len(lista)):
        print(f"  {i} = {lista[i]}")

#############################################################################

################################ Validaciones ################################

#Se decidió dividir las distintas validaciones ya que para ciertos datos existen varias combinaciones.
#Además al tener un menú, es bastante útil únicamente tener que llamar a una función para verificar cierto dato.

#Función encargada de solicitar un entero, en vez de colocar un input normal, se ocupa esta función para evitar que truene el programa, cuando se coloca una cadena de texto en vez de un decimal.
def pedir_entero(mensaje):
    while True:
        try:
            return int(input(mensaje))
        except ValueError:
            print("Error: tiene que ser un número entero.")

#Función encargada de solicitar un decimal, en vez de colocar un input normal, se ocupa esta función para evitar que truene el programa, cuando se coloca una cadena de texto en vez de un decimal.
def pedir_decimal(mensaje):
    while True:
        try:
            return float(input(mensaje))
        except ValueError:
            print("Error: tiene que ser un número decimal.")

#Función encargada de validar que el dato sea mayor a cero, recibe el parámetro del dato, y si no es válido lo encierra en un bucle 
def validar_Datos_Mayores_0(dato):#Cuando el dato es numerico y tiene que ser mayor o igual a 0
    while dato < 0:
        dato = pedir_decimal("El dato no puede ser negativo: ")
    return dato

#Función encargada de validar que la hora recibida sea la correcta, el parámetro de la función es la hora, y si no es válido lo encierra en un bucle. Al final si todo es correcto devuelve el dato
def validar_Hora(dato):#Cuando el dato es hora 
    while dato < 0 or dato > 23:
        dato = pedir_entero("La hora debe estar entre 0 y 23: ")
    return dato

#Función encargada de validar que la opción del cruce sea válida, los parámetros de la función es el índice y la lista de cruces. Si el número ingresado no está en las opciones lo encierra en un bucle. Al final si todo es correcto devuelve el dato.
def validar_cruce(indice, cruces):#Cuando el dato es un cruce
    while indice < 0 or indice >= len(cruces):
        indice = pedir_entero(f"Opcion invalida, elige un numero entre 0 y {len(cruces) - 1}: ")
    return cruces[indice]

#Función encargada de validar que la opción del clime sea válida, los parámetros de la función es el índice y la lista de climas Si el número ingresado no está en las opciones lo encierra en un bucle. Al final si todo es correcto devuelve el dato.
def validar_clima(indice, climas):#Cuando el dato es un clima
    while indice < 0 or indice >= len(climas):
        indice = pedir_entero(f"Opcion invalida, elige un numero entre 0 y {len(climas) - 1}: ")
    return climas[indice]   

#Función encargada de verficar si el día ingresado es mayor o igual que 0 y menor a 6, pata que esté dentro de las opciones
def validar_Dia(dato):#Cuando el dato es un dia
    while dato < 0 or dato > 6:
        dato = pedir_entero("El dia debe estar entre 0 (lunes) y 6 (domingo): ")
    return dato

#Función encargada de validar el rango de un función, por ejempplo precipitación o visbilidad.
#La base de datos solo puede trabajar con límites establecidos, por lo que los parámetros de esta función son el dato, los máximos y mínimos correspondientes.
def validar_Rango(dato, minimo, maximo):#Cuando el dato tiene que estar entre un rango
    while dato < minimo or dato > maximo:
        dato = pedir_decimal(f"El dato debe estar entre {minimo} y {maximo}: ")
    return dato
################################ Fin de Validaciones ################################


######################################      Modelo  #########################

#Función encargada de crear el modelo de regresión lineal en base al cruce.
#En este caso Pandas reduce la complejidad porque convierte tareas que requieren varias funciones y decenas de líneas propias en una sola instrucción ya resuelta: leer y convertir un CSV completo, construir las columnas de 0 y 1 para cada categoría, separar los datos en entrenamiento y prueba, y resolver toda el álgebra de matrices de la regresión (transponer, multiplicar, invertir) quedan reducidos a pd.read_csv(), pd.get_dummies(), train_test_split() y smf.ols().fit().
def cargar_modelo(cruce):
    #Carga la base de datos en una variable
    datos = pd.read_csv("trafico_5_cruces_2024Q1.csv")
    #Nos quedamos solo con las filas de este cruce, para entrenar un modelo propio de el
    datos = datos[datos["cruce"] == cruce]
    #Las variables que tienen que ser un numero en especifico a palabra las vuelve dummis, es decir columnas con True o False
    d_hora = pd.get_dummies(datos["hora"], prefix="hora", dtype=int).drop(columns="hora_0")
    d_dia = pd.get_dummies(datos["dia_semana"], prefix="dia", dtype=int).drop(columns="dia_0")
    d_clima = pd.get_dummies(datos["clima"], prefix="clima", dtype=int).drop(columns="clima_Parcialmente nublado", errors="ignore")
    #Concatenamos las distintas columnas dummis con las numericas
    tabla = pd.concat([datos[["precipitacion_mm", "vehiculos"]], d_hora, d_dia, d_clima], axis=1)
    #Separamos la base de dato en dos para entrenamiento y pruebas
    entrenamiento, test = train_test_split(tabla, test_size=0.2, random_state=42)
    variables = [c for c in entrenamiento.columns if c != "vehiculos"]
    #Formula para calcular la regresion lineal de vehiculos
    formula = "vehiculos ~ " + " + ".join('Q("' + c + '")' for c in variables)
    #Entrenamos el modelo
    modelo = smf.ols(formula=formula, data=entrenamiento).fit()
    #Regresamos el modelo
    return modelo, modelo.resid.std()


#Función encargada de recibir y calcular el valor predicho.
#Parámetros: Modelo(el cual contiene los coeficiente y se utliza la función params para guardarlo), hora, dia, lluvia, clima
#Lógica: La función recibe los datos que se ingresaron por el usuario, y cada uno lo va multiplicando por su coeficiente y lo va añadiendo al total.
#Qué se devuelve: El número de carros predichos para esa hora.
def esperado(modelo, hora, dia, lluvia, clima):#Funcion para predecir valores en base a la regresion lineal
    total = modelo.params["Intercept"]
    total = total + modelo.params['Q("precipitacion_mm")'] * lluvia
    if hora != 0:
        total = total + modelo.params.get('Q("hora_' + str(hora) + '")', 0)
    if dia != 0:
        total = total + modelo.params.get('Q("dia_' + str(dia) + '")', 0)
    if clima != "Parcialmente nublado":
        total = total + modelo.params.get('Q("clima_' + clima + '")', 0)
    return total
###############################Fin modelo #######################



########################### Promedios y cosas ####################################
#Función encargada de calcular el promedio de precipitación y de visibilidad, en base a la hora,el cruce y el clima
#Parámetros: la base de datos, la hora ingresada, el clima  y el cruce
#Lógica: Con un for que no llama al valor sino al índice, ya que en este caso será más útil saber la posición.
#Las filas que se toman en cuenta son únicamente en las que la hora, el cruce y el clima son iguales. 
#Cuando se halla esa fila se suma a dos acumuladores(una para la precipitación y otros para la visibilidad), además cuando se halla la fila se actualiza un contador.
#Si el contador es 0 se devuelve un 0,0 que indicara que dicho valor no existe. Si no es 0 se usa el contador para hallar el promedio.
# #Qué se devuelve: El promedio de precipitación y visibilidad para esa hora, clima y cruce.
def clima_adverso(Base_de_Datos,hora,cruce,clima):#Funcion para sacar el promedio de la precipitacion y la visibilidad
    contador = 0
    promedio_precipitacion = 0
    promedio_visibilidad = 0
    for i in range(len(Base_de_Datos)):#Recorremos la base de datos
        #Cuando la hora, el cruce y el clima coincidan con los dados se toma en cuenta el valor
        if hora == Base_de_Datos[i][0] and cruce == Base_de_Datos[i][2] and clima == Base_de_Datos[i][8]:
            contador += 1
            promedio_precipitacion += Base_de_Datos[i][6]
            promedio_visibilidad += Base_de_Datos[i][7]
    #Si no hay registros con ese clima a esa hora, se devuelve 0,0 para no dividir entre cero
    if contador == 0:
        return 0, 0    
    #Calculamos los promedios
    promedio_visibilidad = promedio_visibilidad/contador
    promedio_precipitacion = promedio_precipitacion/contador
    #Regresamos los promedios
    return promedio_visibilidad,promedio_precipitacion


#Función encargada de calcular el promedio de la velocidad y el núermo de autos, en base a la hora y el cruce
#Parámetros: la base de datos, la hora ingresada y el cruce
#Lógica: Con un for que no llama al valor sino al índice, ya que en este caso será más útil saber la posición.
#Las filas que se toman en cuenta son únicamente en las que la hora, el cruce son iguales. 
#Cuando se halla esa fila se suma a dos acumuladores(una para la velocidad y otro para el número de los auros), además cuando se halla la fila se actualiza un contador.
# #Qué se devuelve: El promedio de la velocidad y autos  para esa hora y cruce.
def congestionAutos(Base_de_Datos,hora,cruce):#Funcion para sacar el promedio de la velocidad y autos
    promedio_autos = 0
    promedio_velocidad = 0
    contador = 0
    for i in range(len(Base_de_Datos)):#Recorremos la base de datos
        #Cuando la hora y  el cruce coincidan con los dados se toma en cuenta el valor
        if hora == Base_de_Datos[i][0] and cruce == Base_de_Datos[i][2]:
            promedio_autos += Base_de_Datos[i][3]
            promedio_velocidad += Base_de_Datos[i][4]
            contador += 1
    if contador == 0:
            return 0, 0
    #Calculamos los promedios
    promedio_velocidad = promedio_velocidad/contador
    promedio_autos = promedio_autos / contador
    #Regresamos los promedios
    return promedio_autos, promedio_velocidad

#############################Reportes y valores esperados######################################
#Funcion para calcular valores futuros dado los valores dados por el usuario
#Parámetros: la base de datos, la hora inicial, el modelo, dia, hora final, cruce, clima
#Lógica: Con un for repitirá un mismo ciclo desde la hora inicial hasta la final.
#En base a la hora, el cruce y el cima, calcula el promedio de autos, la lluvia promedio, la visibilidad y el clima se lo llama sin embargo no tienen ninguna función
#Una vez calculado los promedios se los ocupa como parametros en la función esperado(). Este haciendo uso del modelo de regresión calcula el número de carros esperados para esa hora.
#Si el promedio de auto es mayor que 0 y lo esperado supera al promedio, se imprime un mensaje indicando que a esa hora se espera más de lo normal, en caso contrario se indicara que es un tráfico común.
#Al final se hace una sumatoria indicado el número de carros que se esperan
# #Qué se devuelve: La predicción con un mensaje dependiendo del número de carros.
def informe_futuro(Base_de_Datos, modelo, dia, hora_inicial, hora_final, cruce, clima):
    DIAS= ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    print(f"Informe del {DIAS[dia]} de {hora_inicial}:00 a {hora_final}:00 en {cruce}:")
    total = 0
    for hora in range(hora_inicial, hora_final + 1):#Recorre un for por la cantidad de horas que hay entre las dos dadas por el usuario +1
        visibilidad, lluvia_normal = clima_adverso(Base_de_Datos, hora, cruce, clima)#Llamamos a la funcion de los promedios del clima
        promedio_autos, promedio_velocidad = congestionAutos(Base_de_Datos, hora, cruce)#Llamamos a la funcion de los promedios de velocidad y trafico
        exp = esperado(modelo, hora, dia, lluvia_normal, clima)#Llamamos a la funcion de la ecuacion para predecir el trafico
        if promedio_autos > 0 and exp > promedio_autos:
            #Si el promedio de autos es mayor a 0 y la prediccion de autos es mayor al promedio
            print(f"Hora {hora}: se esperan {round(exp)} carros, mas de lo usual ({promedio_autos:.0f}).")
        else:
            #En caso de que la prediccion sea menor al promedio     
            print(f"Hora {hora}: se esperan {round(exp)} carros, trafico normal (usual {promedio_autos:.0f}).")
        total += exp
    print(f"Total esperado de {hora_inicial}:00 a {hora_final}:00 = {round(total)} carros")


"""
Compara la visibilidad y la lluvia que dio el usuario contra el historial
de ese cruce, a esa hora y con ese clima.

Parametros:
    Base_de_Datos (list): matriz con los registros del CSV.
    visibilidadCarretera (float): visibilidad actual en km.
    precipitacionCarretera (float): lluvia actual en mm.
    horaCarretera (int): hora del dia (0-23).
    cruceCarretera (str): nombre del cruce.
    climaCarretera (str): nombre del clima.

Regresa:
    int: numero de alertas de clima (0, 1 o 2).
"""
def alertas_clima(Base_de_Datos, visibilidadCarretera, precipitacionCarretera, horaCarretera, cruceCarretera, climaCarretera):

    alerta_clima = 0
    visibilidad, precipitacion = clima_adverso(Base_de_Datos, horaCarretera, cruceCarretera, climaCarretera)

    #Si no hay historial de ese clima a esa hora, no hay contra que comparar
    if visibilidad == 0 and precipitacion == 0:
        print("No hay historial de ese clima a esa hora, no se compara lluvia ni visibilidad.\n")
        return 0

    #Comparamos la visibilidad dada por el usuario con la promedio
    if visibilidadCarretera < visibilidad:
        alerta_clima += 1
        print(f"Cuidado hay mas niebla de lo normal, el promedio de visibilidad es de {visibilidad:.2f}\n")

    #Comparamos la precipitacion dada por el usuario con la promedio
    if precipitacionCarretera == 0:
        print("No hay lluvia en este momento.\n")
    elif precipitacionCarretera > precipitacion:
        alerta_clima += 1
        print(f"Cuidado esta lloviendo mas fuerte de lo normal, el promedio es de {precipitacion:.2f}\n")

    return alerta_clima


"""
Compara los coches y la velocidad que dio el usuario contra el promedio
historico y contra lo que predice el modelo de regresion.

Parametros:
    Base_de_Datos (list): matriz con los registros del CSV.
    modelo: modelo de regresion entrenado para el cruce.
    desviacion (float): desviacion estandar de los residuos del modelo.
    congestionCarretera (int): coches por hora que reporta el usuario.
    velocidadCarretera (float): velocidad promedio actual en km/h.
    horaCarretera (int): hora del dia (0-23).
    diaCarretera (int): dia de la semana (0 = lunes).
    cruceCarretera (str): nombre del cruce.
    climaCarretera (str): nombre del clima.
    precipitacionCarretera (float): lluvia actual en mm.
    hay_alerta_clima (bool): True si ya hubo alerta de lluvia o niebla.

Regresa:
    int: numero de alertas de trafico (0, 1 o 2).
"""

def alertas_trafico(Base_de_Datos, modelo, desviacion, congestionCarretera, velocidadCarretera, horaCarretera, diaCarretera, cruceCarretera, climaCarretera, precipitacionCarretera, hay_alerta_clima):
    
    alerta_trafico = 0
    promedio_autos, promedio_velocidad = congestionAutos(Base_de_Datos, horaCarretera, cruceCarretera)

    #Mas carros de lo normal y mas lentos: congestion
    if congestionCarretera > promedio_autos and velocidadCarretera < promedio_velocidad:
        alerta_trafico += 1
        print(f"Alerta de congestion: hay mas carros de lo normal ({promedio_autos:.1f}) y van mas lento de lo usual ({promedio_velocidad:.1f} km/h).\n")
        #Solo se recomienda mas verde si el clima no es un riesgo
        if not hay_alerta_clima:
            print("Recomendacion: Extender el tiempo de luz verde (+15s) en el semaforo.\n")
    elif congestionCarretera > promedio_autos:
        print(f"Hay mas carros de lo normal ({promedio_autos:.1f}), pero el trafico fluye a buena velocidad.\n")

    #Comparamos la lectura del usuario contra lo que predice el modelo (+/- 2 desviaciones)
    exp = esperado(modelo, horaCarretera, diaCarretera, precipitacionCarretera, climaCarretera)
    if congestionCarretera > exp + 2 * desviacion:
        alerta_trafico += 1
        print(f"Congestion anormal: se detectaron {congestionCarretera} carros y se esperaban unos {round(exp)} carros.\n")
    elif congestionCarretera < exp - 2 * desviacion:
        print(f"Lectura sospechosa (posible falla del sensor): se detectaron {congestionCarretera} carros y se esperaban unos {round(exp)} carros.\n")
        print("Recomendacion: Mantener horario fijo del semaforo y revisar el sensor.\n")
    else:
        print(f"Trafico normal: se esperaban unos {round(exp)} carros.\n")

    return alerta_trafico


"""
Imprime la recomendacion final del semaforo segun el numero de alertas.

Parametros:
    alerta (int): total de alertas (operador + clima + trafico).
"""

def recomendacion_semaforo(alerta):

    match alerta:
        case 0:
            print("Condiciones normales, mantener horario habitual del semaforo.\n")
        case 1:
            print("Alerta baja: agregar 10 segundos de rojo de seguridad entre cada cambio de luz.\n")
        case 2:
            print("Alerta media: agregar 20 segundos de rojo de seguridad entre cada cambio de luz.\n")
        case _:
            print("Alerta alta: agregar 30 segundos de rojo de seguridad y avisar a transito.\n")


"""
Junta las alertas del operador, del clima y del trafico, y da la
recomendacion final del semaforo.

Parametros: los datos que capturo el usuario en la opcion 1, el modelo,
su desviacion y la lista de observaciones del cruce.

Regresa:
    int: total de alertas.
"""

def alertas(Base_de_Datos, modelo, desviacion, visibilidadCarretera, precipitacionCarretera, congestionCarretera, velocidadCarretera, horaCarretera, diaCarretera, cruceCarretera, climaCarretera, observaciones):
    
    alerta = 0

    #Si el operador registro observaciones en este cruce, cuentan como una alerta
    if observaciones:
        alerta += 1
        for mensaje in observaciones:
            print(f"Alerta reportada por el usuario: {mensaje}\n")

    alerta_clima = alertas_clima(Base_de_Datos, visibilidadCarretera, precipitacionCarretera, horaCarretera, cruceCarretera, climaCarretera)
    alerta += alerta_clima

    alerta += alertas_trafico(Base_de_Datos, modelo, desviacion, congestionCarretera, velocidadCarretera, horaCarretera, diaCarretera, cruceCarretera, climaCarretera, precipitacionCarretera, alerta_clima > 0)

    recomendacion_semaforo(alerta)
    return alerta



############################Grafica#############################################

#Funcion que grafica el trafico por hora contra los que da el usuario
#Parámetros:Base_de_Datos, cruce, hora_actual, autos_actuales
#Lógica: Crea dos listas, una para horas, y otra para promedio que se irá llenando ocupando la función para calcular el promeido de autos.
#Teniendo las dos listas completadas, la función haciento uso de la librería importada, construye el grafica de dispersión.
#Qué devuelve: Un gráfico de dispersión unido por líneas. EJE X:Hora, EJE Y: Promedio de autos. Marca en rojo la hora actual y los autos actuales.
def graficar_perfil_hora(Base_de_Datos, cruce, hora_actual, autos_actuales): 
    horas = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]
    promedios = []
    for h in horas:
        prom_autos, velocidad = congestionAutos(Base_de_Datos, h, cruce)
        promedios.append(prom_autos)

    plt.figure(figsize=(9, 4))
    plt.plot(horas, promedios, marker='o', label='Promedio histórico')
    plt.scatter([hora_actual], [autos_actuales], color='red', s=100, zorder=5, label='Lectura actual')
    plt.title(f'Tráfico promedio por hora en {cruce}')
    plt.xlabel('Hora del día')
    plt.ylabel('Vehículos por hora')
    plt.xticks(horas)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    

#Funcion que grafica la velocidad cuando hay accidentesñ
#Parámetros:Base_de_Datos, cruce.
#Lógica: Crea cuatro listas, vehiculos y velocidad con accidentes y sin accidentes
#Teniendo las dos listas se ejecuta un for que recorre la base de datos, únicamente si la en fila la columna del cruce coincide con el cruce recibido en los parámetros, se toma en cuenta.
#Dentro de las filas que se toman en cuenta con un if anidado se verficia si esa fila tiene o no accidente y dependiendo de eso se las ingresa a su respectiva lista.
#Ya con las listas y haciendo uso de la libreria de matplotlib se grafica los puntos de velocidad y vehiculos sin accidente en color azul y una gráfica de velocidad y vehículos con accidente en color rojo.
# Qué devuelve: Un gráfico de dsipersión. EJE X:Número de vehículos, EJE Y: Velocidad promedio. Marca en rojo los puntos con accidentes.


def graficar_volumen_velocidad(Base_de_Datos, cruce):
    veh_norm, vel_norm = [], []
    veh_acc, vel_acc = [], []

    for fila in Base_de_Datos:
        if fila[2] == cruce:
            if fila[5] >= 1:  # accidentes == 1
                veh_acc.append(fila[3])
                vel_acc.append(fila[4])
            else:   #No hay accidentes
                veh_norm.append(fila[3])
                vel_norm.append(fila[4])

    plt.figure(figsize=(8, 5))
    plt.scatter(veh_norm, vel_norm, alpha=0.3, label='Sin accidente')
    plt.scatter(veh_acc, vel_acc, color='red', s=50, label='Con accidente')
    plt.title(f'Volumen vs. Velocidad en {cruce}')
    plt.xlabel('Vehículos por hora')
    plt.ylabel('Velocidad promedio (km/h)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
#################################################################################

#Muestra una tabla de referencia para que el usuario sepa que valor de visibilidad escribir. No recibe parametros.
def opciones_visibilidad():
    print("""Visibilidad (referencia):
  0  a 3   km = Niebla (mala visibilidad)
  3  a 7   km = Regular
  7  a 15  km = Despejado (buena visibilidad)""")


#Muestra una tabla de referencia para que el usuario sepa que valor de lluvia escribir. No recibe parametros.
def opciones_lluvia():
    print("""Lluvia (referencia):
  0  a 2   mm = Chispeando / casi sin lluvia
  2  a 15  mm = Lluvia
  15 a 50  mm = Lluvia extrema""")


def main():
    #Lista con todos los cruces
    CRUCES = ["Jl. Sudirman - Bundaran HI", "Jl. Thamrin - Monas", "Jl. Rasuna Said - Setiabudi", "Jl. Satrio - Mega Kuningan", "Jl. Jend. Gatot Subroto - Slipi"]
    #Lista con todos los climas
    CLIMAS = ["Parcialmente nublado", "Nublado", "Lluvia ligera", "Lluvia moderada", "Lluvia intensa", "Tormenta", "Niebla"]
    #LISTA con todos los días
    DIAS= ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    #Dar una buena bienvenida al usuario para tenga que sienta intuitivo el programa
    inicio_sistema()
    input("\nPresiona Enter para iniciar el programa\n")
    #Cargamos la base de datos y el modelo
    print("Cargando la base de datos...")
    Base_de_Datos = cargar_datos()

    print("Listo.")
    observaciones_por_cruce = [[], [], [], [], []]

    while True:
        observaciones=[]
        #GUARDAR LA VARIABLE DEVUELTA POR LA FUNCIÓN MENU
        opcion=menu()
        #Aqui esta el menu
        match opcion:

            case "1":#Informe actual, reporte y graficas
                
                print("Climas disponibles:")
                mostrar_opciones(CLIMAS)
                climaCarretera = pedir_entero("Que clima hay (0-6): ")
                climaCarretera = validar_clima(climaCarretera, CLIMAS)

                opciones_visibilidad()
                visibilidadCarretera = pedir_decimal("\nVisibilidad de la carretera en km (0 a 15 km): ")
                visibilidadCarretera = validar_Rango(visibilidadCarretera, 0, 15)

                if climaCarretera in ["Lluvia ligera", "Lluvia moderada", "Lluvia intensa", "Tormenta"]:
                    opciones_lluvia()
                    precipitacionCarretera = pedir_decimal("\nLluvia en mm (1 a 50): ")
                    precipitacionCarretera = validar_Rango(precipitacionCarretera, 1, 50)
                else:
                    precipitacionCarretera = 0 # Debido a que el clima no es lluvioso
                congestionCarretera = pedir_entero("\nNúmero de coches en la carretera (hora pico ronda 150, de madrugada ronda 20): ")
                congestionCarretera = int(validar_Datos_Mayores_0(congestionCarretera))

                velocidadCarretera = pedir_decimal("\nVelocidad promedio de los carros (km/h) (trafico fluido = 60, embotellado = 10): ")
                velocidadCarretera = validar_Datos_Mayores_0(velocidadCarretera)

                horaCarretera = pedir_entero("\nQue hora es (0-23): ")
                horaCarretera = validar_Hora(horaCarretera)
                
                print("\nDías:")
                mostrar_opciones(DIAS)
                diaCarretera = pedir_entero("\nQue dia en numero es: ")
                diaCarretera = validar_Dia(diaCarretera)    
                
                print("\nCruces disponibles:")
                mostrar_opciones(CRUCES)
                cruceCarretera = pedir_entero("\nQue cruce se analizará (0-4): ")
                cruceCarretera = validar_cruce(cruceCarretera, CRUCES)
                posicion = CRUCES.index(cruceCarretera)
                observaciones = observaciones_por_cruce[posicion]

                #Entrenamos el modelo especificamente para el cruce que se eligio
                print("Entrenando el modelo de regresion para este cruce...")
                modelo, desviacion = cargar_modelo(cruceCarretera)

                print()
                print("="*25)
                print("--- EVALUACION ACTUAL ---")
                alertas(
                        Base_de_Datos, modelo, desviacion,
                        visibilidadCarretera, precipitacionCarretera,
                        congestionCarretera, velocidadCarretera,
                        horaCarretera, diaCarretera, cruceCarretera, climaCarretera,
                        observaciones)
                

                graficar_perfil_hora(Base_de_Datos, cruceCarretera, horaCarretera, congestionCarretera)
                graficar_volumen_velocidad(Base_de_Datos, cruceCarretera)
                print("\nCierra las ventanas de las graficas para continuar.")
                plt.show()

                pausa()

            case "2":#Prediccion de las proximas dos horas
                horaCarretera = pedir_entero("Que hora es (0-23) (ej. 8 para las 8am): ")
                horaCarretera = validar_Hora(horaCarretera)

                
                print("Días:")
                mostrar_opciones(DIAS)
                diaCarretera = pedir_entero("Que dia en numero es: ")
                diaCarretera = validar_Dia(diaCarretera)

                print("Cruces disponibles:")
                mostrar_opciones(CRUCES)
                cruceCarretera = pedir_entero("Que cruce se analizará (0-4): ")
                cruceCarretera = validar_cruce(cruceCarretera, CRUCES)
                
                print("Climas disponibles:")
                mostrar_opciones(CLIMAS)
                climaCarretera = pedir_entero("Que clima hay (0-6): ")
                climaCarretera = validar_clima(climaCarretera, CLIMAS)

                print("Entrenando el modelo de regresion...")
                modelo, desviacion = cargar_modelo(cruceCarretera)
                
                print("="*52)
                print("\n\n--- INFORME FUTURO ---")
                hora_final = min(horaCarretera + 2, 23)
                informe_futuro(Base_de_Datos, modelo, diaCarretera, horaCarretera, hora_final, cruceCarretera, climaCarretera)
                pausa()

            case "3":#Registrar una observacion a mano
                

                print("En qué cruce se reporta la alerta:")
                mostrar_opciones(CRUCES)
                cruceCarretera = pedir_entero("Que cruce se analizará (0-4): ")
                cruceCarretera = validar_cruce(cruceCarretera, CRUCES)

                mensaje = input("Cual es el mensaje de alerta: ")

                while mensaje=="":
                    print("Error, no puede dejar el espacio en blanco")
                    mensaje = input("Cual es el mensaje de alerta: ")

                posicion = CRUCES.index(cruceCarretera)
                observaciones_por_cruce[posicion].append(mensaje)
                print(f"Alerta registrada en el cruce {CRUCES[posicion]}: {mensaje}")
                print(f"Alertas reportadas por el usuario en el cruce {CRUCES[posicion]}: {len(observaciones_por_cruce[posicion])}")

                pausa()


            case "4":#Salir del programa
                #Funcion que muestra la pantalla de despedida al cerrar el programa. No recibe parametros.
                despedida()
                break

main()