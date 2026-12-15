import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

g = 9.81
rho = 1.23
R = 6                     
d_pente = 31              
sin_a = 2 / 31
cos_a = np.sqrt(1 - sin_a**2)
largeur_ravin = 9        
denivele = 1              
d_fin = 10               

voitures = {
    "Dodge Charger R/T":     [1760, 5.1, 5.28, 1.95, 1.35, 0.38, 0.3, 0.1],
    "Toyota Supra Mk IV":    [1615, 5.0, 4.51, 1.81, 1.27, 0.29, 0.3, 0.1],
    "Chevrolet Camaro":      [1498, 5.3, 4.72, 1.88, 1.30, 0.35, 0.3, 0.1],
    "Mazda RX-7 FD":         [1385, 5.2, 4.30, 1.75, 1.23, 0.28, 0.3, 0.1],
    "Nissan Skyline R34":    [1540, 5.8, 4.60, 1.79, 1.36, 0.34, 0.3, 0.1],
    "Mitsubishi Lancer VII": [1600, 5.0, 4.51, 1.81, 1.48, 0.28, 0.3, 0.1],
}


noms = list(voitures.keys())

print("Choisissez une voiture :")
for numero in range(len(noms)):
    print("  ", numero + 1, "-", noms[numero])
choix = int(input("Numéro de la voiture : "))
while choix < 1 or choix > len(noms):
    choix = int(input("Numéro invalide, recommencez : "))
voiture_choisie = noms[choix - 1]

reponse = input("Mettre la jupe avant ? (o/n) : ")
jupe = reponse.lower() == "o"

reponse = input("Mettre les ailerons ? (o/n) : ")
ailerons = reponse.lower() == "o"

print("Utiliser le NOS ?")
print("   0 - Pas de NOS")
print("   1 - Sur la piste d'élan")
print("   2 - Dans le looping")
print("   3 - Sur la fin de piste")
choix_nos = int(input("Votre choix : "))
while choix_nos < 0 or choix_nos > 3:
    choix_nos = int(input("Choix invalide, recommencez : "))
nos = ["aucun", "pente", "looping", "fin"][choix_nos]
print()

m, aM, longueur, largeur, hauteur, Cx, Cz, mu = voitures[voiture_choisie]


F = m * aM                
if jupe:                   
    m = m + 15
    Cx = Cx * 0.95
if ailerons:              
    m = m + 30
    Cz = Cz * 1.10
aM = F / m                

aM_pente = aM
aM_looping = aM
aM_fin = aM
if nos == "pente":        
    aM_pente = aM * 1.30
if nos == "looping":
    aM_looping = aM * 1.30
if nos == "fin":
    aM_fin = aM * 1.30

k = 0.5 * rho * largeur * hauteur * Cx   
T = Cx * largeur * hauteur              
P = Cz * longueur * largeur             

t = np.arange(0, 5, 0.0001)

def der_pente(Y, t):
    x = Y[0]
    v = Y[1]
    derive = aM_pente + g * (sin_a - mu * cos_a) - (k / m) * v**2
    return [v, derive]

Y = odeint(der_pente, [0, 0], t)
x1 = Y[:, 0]
v1 = Y[:, 1]
i1 = np.argmax(x1 >= d_pente)
t_pente = t[i1]
v_bas = v1[i1]

def der_looping(S, t):
    theta = S[0]
    thetap = S[1]
    thetapp = aM_looping / R - (g / R) * (np.sin(theta) + mu * np.cos(theta)) - (mu + k * R / m) * thetap**2
    return [thetap, thetapp]

S = odeint(der_looping, [0, v_bas / R], t)
theta = S[:, 0]
thetap = S[:, 1]
i2 = np.argmax(theta >= 2 * np.pi)
N = m * (g * np.cos(theta[:i2+1]) + R * thetap[:i2+1]**2)
passe_looping = theta[i2] >= 2 * np.pi and np.all(N >= 0)
t_looping = t[i2]
v2 = R * thetap
v_sortie = v2[i2]

def der_saut(S, t):
    vx = S[2]
    vy = S[3]
    v = np.sqrt(vx**2 + vy**2)
    ax = -rho / (2 * m) * v * (T * vx + P * vy)
    ay = -rho / (2 * m) * v * (T * vy - P * vx) - g
    return [vx, vy, ax, ay]

S = odeint(der_saut, [0, 0, v_sortie, 0], t)
x3 = S[:, 0]
y3 = S[:, 1]
i3 = np.argmax(y3 <= -denivele)
t_saut = t[i3]
distance = x3[i3]
v_atterrissage = S[i3, 2]
passe_ravin = distance >= largeur_ravin

def der_fin(Y, t):
    x = Y[0]
    v = Y[1]
    derive = aM_fin - mu * g - (k / m) * v**2
    return [v, derive]

Y = odeint(der_fin, [0, v_atterrissage], t)
x4 = Y[:, 0]
v4 = Y[:, 1]
i4 = np.argmax(x4 >= d_fin)
t_fin = t[i4]

t_total = t_pente + t_looping + t_saut + t_fin

print("Voiture :", voiture_choisie)
print("Accessoires : jupe =", jupe, "| ailerons =", ailerons, "| NOS =", nos)
print("Piste d'élan : t =", round(t_pente, 2), "s   vitesse en bas =", round(v_bas, 2), "m/s")
print("Looping      : t =", round(t_looping, 2), "s   vitesse de sortie =", round(v_sortie, 2), "m/s")
print("Ravin        : t =", round(t_saut, 3), "s   distance =", round(distance, 2), "m")
print("Fin de piste : t =", round(t_fin, 2), "s   vitesse à l'arrivée =", round(v4[i4], 2), "m/s")

if not passe_looping:
    print("-> La voiture tombe dans le looping")
elif not passe_ravin:
    print("-> La voiture tombe dans le ravin")
else:
    print("Temps total :", round(t_total, 2), "s")
    if t_total < 8:
        print("-> Circuit réussi en moins de 8 s : Dom Toretto gagne la course !")
    else:
        print("-> Circuit réussi, mais en plus de 8 s : la course est perdue")

vitesse_saut = np.sqrt(S[:i3+1, 2]**2 + S[:i3+1, 3]**2)
plt.figure()
plt.plot(t[:i1+1], v1[:i1+1], label="Piste d'élan")
plt.plot(t_pente + t[:i2+1], v2[:i2+1], label="Looping")
plt.plot(t_pente + t_looping + t[:i3+1], vitesse_saut, label="Saut du ravin")
plt.plot(t_pente + t_looping + t_saut + t[:i4+1], v4[:i4+1], label="Fin de piste")
plt.grid()
plt.xlabel("Temps (en s)")
plt.ylabel("Vitesse (en m/s)")
plt.title("Vitesse de la " + voiture_choisie + " sur tout le circuit")
plt.legend()
plt.show()
