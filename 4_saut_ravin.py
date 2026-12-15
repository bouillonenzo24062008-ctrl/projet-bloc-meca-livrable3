import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt


g = 9.81
rho = 1.23
largeur_ravin = 9              
denivele = 1                   


voitures = [
    ["Dodge Charger R/T",     1760, 5.28, 1.95, 1.35, 0.38, 0.3, 19.43],
    ["Toyota Supra Mk IV",    1615, 4.51, 1.81, 1.27, 0.29, 0.3, 19.31],
    ["Chevrolet Camaro",      1498, 4.72, 1.88, 1.30, 0.35, 0.3, 19.73],
    ["Mazda RX-7 FD",         1385, 4.30, 1.75, 1.23, 0.28, 0.3, 19.61],
    ["Nissan Skyline R34",    1540, 4.60, 1.79, 1.36, 0.34, 0.3, 20.48],
    ["Mitsubishi Lancer VII", 1600, 4.51, 1.81, 1.48, 0.28, 0.3, 19.30],
]

t = np.arange(0, 1, 0.0001)


def saut(m, T, P, v0):
    """Résout le saut pour une vitesse de départ v0 (horizontale).
    Renvoie x, y, le temps de chute, la distance parcourue et la vitesse d'atterrissage."""

    
    def der(S, t):
        vx = S[2]
        vy = S[3]
        v = np.sqrt(vx**2 + vy**2)
        ax = -rho/(2*m) * v * (T*vx + P*vy)
        ay = -rho/(2*m) * v * (T*vy - P*vx) - g
        return [vx, vy, ax, ay]

    S = odeint(der, [0, 0, v0, 0], t)      
    x = S[:, 0]
    y = S[:, 1]
    vx = S[:, 2]
    vy = S[:, 3]
    v = np.sqrt(vx**2 + vy**2)              

    i = np.argmax(y <= -denivele)            
    return t[:i+1], vx[:i+1], vy[:i+1], x[:i+1], y[:i+1], t[i], x[i], vx[i]


def vitesse_minimale(m, T, P):
    """Cherche la plus petite vitesse de départ qui permet de franchir 9 m (dichotomie)."""
    v_bas, v_haut = 10, 30
    for _ in range(30):
        v_milieu = (v_bas + v_haut) / 2
        if saut(m, T, P, v_milieu)[6] >= largeur_ravin:
            v_haut = v_milieu
        else:
            v_bas = v_milieu
    return v_haut


fig1, (gx, gy) = plt.subplots(1, 2, figsize=(11, 4))   
fig2 = plt.figure()        
noms, distances = [], []   

for voiture in voitures:
    nom, m, longueur, largeur, hauteur, Cx, Cz, v0 = voiture
    T = Cx * largeur * hauteur         
    P = Cz * longueur * largeur        

    ts, vx, vy, x, y, t_saut, x_arrivee, v_atterrissage = saut(m, T, P, v0)
    v_min = vitesse_minimale(m, T, P)

    print(nom)
    print("   Vitesse de sortie du looping :", round(v0, 2), "m/s")
    print("   Vitesse minimale pour le ravin :", round(v_min, 2), "m/s")
    print("   Distance parcourue à y = -1 m :", round(x_arrivee, 2), "m")
    print("   Durée du saut :", round(t_saut, 3), "s")
    print("   Vitesse horizontale à l'atterrissage :", round(v_atterrissage, 2), "m/s")
    if x_arrivee >= largeur_ravin:
        print("   -> La voiture passe le ravin")
    else:
        print("   -> La voiture tombe dans le ravin")

    gx.plot(ts, vx, label=nom)
    gy.plot(ts, vy, label=nom)
    plt.figure(fig2.number)
    plt.plot(x, y, label=nom)
    noms.append(nom)
    distances.append(x_arrivee)

gx.set_title("Vitesse horizontale v_x pendant le saut")
gy.set_title("Vitesse verticale v_y pendant le saut")
for g_ in (gx, gy):
    g_.grid()
    g_.set_xlabel("Temps (en s)")
    g_.set_ylabel("Vitesse (en m/s)")
gx.legend(fontsize=7)
fig1.tight_layout()

plt.figure(fig2.number)
plt.plot(largeur_ravin, -denivele, "o", color="red", markersize=8, label="Point d'arrivée (9 ; -1)")
plt.axvline(largeur_ravin, color="red", ls="--", lw=1)          

plt.grid()
plt.xlabel("Distance horizontale x (en m)")
plt.ylabel("Hauteur y (en m)")
plt.title("Trajectoire des voitures dans le ravin")
plt.legend(fontsize=7, loc="upper right")

plt.figure()
couleurs = ["green" if dist >= largeur_ravin else "red" for dist in distances]
plt.bar(noms, distances, color=couleurs)
plt.axhline(largeur_ravin, color="black", ls="--", lw=1.5, label="Largeur du ravin (9 m)")
for i, dist in enumerate(distances):
    plt.text(i, dist + 0.01, str(round(dist, 2)) + " m", ha="center", fontsize=8)
plt.ylim(8.5, 9.6)
plt.ylabel("Distance parcourue à y = -1 m (en m)")
plt.title("Distance de saut : vert = passe, rouge = tombe")
plt.xticks(rotation=20, fontsize=8)
plt.legend()
plt.tight_layout()
plt.show()
