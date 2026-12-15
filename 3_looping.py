import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt


g = 9.81
rho = 1.23
R = 6                          


voitures = [
    ["Dodge Charger R/T",     1760, 5.1, 1.95, 1.35, 0.38, 0.1, 17.08],
    ["Toyota Supra Mk IV",    1615, 5.0, 1.81, 1.27, 0.29, 0.1, 16.92],
    ["Chevrolet Camaro",      1498, 5.3, 1.88, 1.30, 0.35, 0.1, 17.43],
    ["Mazda RX-7 FD",         1385, 5.2, 1.75, 1.23, 0.28, 0.1, 17.28],
    ["Nissan Skyline R34",    1540, 5.8, 1.79, 1.36, 0.34, 0.1, 18.30],
    ["Mitsubishi Lancer VII", 1600, 5.0, 1.81, 1.48, 0.28, 0.1, 16.91],
]

t = np.arange(0, 10, 0.001)


def looping(m, aM, k, mu, v0):
    """Résout le mouvement dans le looping pour une vitesse d'entrée v0.
    Renvoie le temps, la vitesse, N, et si la voiture a fait le tour sans tomber."""

    
    def der(S, t):
        theta = S[0]
        thetap = S[1]
        thetapp = aM/R - (g/R)*(np.sin(theta) + mu*np.cos(theta)) - (mu + k*R/m)*thetap**2
        return [thetap, thetapp]

    S = odeint(der, [0, v0/R], t)       
    theta = S[:, 0]
    thetap = S[:, 1]

    N = m * (g*np.cos(theta) + R*thetap**2)     

   
    if np.any(theta >= 2*np.pi):
        i = np.argmax(theta >= 2*np.pi)          
    else:
        i = len(t) - 1
    passe = np.all(N[:i+1] >= 0) and theta[i] >= 2*np.pi
    return t[:i+1], R*thetap[:i+1], N[:i+1], passe


def vitesse_minimale(m, aM, k, mu):
    """Cherche la plus petite vitesse d'entrée qui permet de faire le tour (N >= 0)."""
    v_bas, v_haut = 0, 30
    for _ in range(30):                          
        v_milieu = (v_bas + v_haut) / 2
        if looping(m, aM, k, mu, v_milieu)[3]:
            v_haut = v_milieu
        else:
            v_bas = v_milieu
    return v_haut


plt.figure()

for voiture in voitures:
    nom, m, aM, largeur, hauteur, Cx, mu, v0 = voiture
    S_frontale = largeur * hauteur
    k = 0.5 * rho * S_frontale * Cx

    tl, v, N, passe = looping(m, aM, k, mu, v0)
    v_min = vitesse_minimale(m, aM, k, mu)

    print(nom)
    print("   Vitesse d'entrée (bas de la pente) :", round(v0, 2), "m/s")
    print("   Vitesse minimale d'entrée          :", round(v_min, 2), "m/s")
    print("   Temps dans le looping              :", round(tl[-1], 2), "s")
    print("   Vitesse de sortie du looping       :", round(v[-1], 2), "m/s")
    print("   N minimale                         :", round(N.min()), "N")
    if passe:
        print("   -> La voiture passe le looping")
    else:
        print("   -> La voiture tombe dans le looping")

    plt.plot(tl, v, label=nom)

plt.grid()
plt.xlabel("Temps (en s)")
plt.ylabel("Vitesse (en m/s)")
plt.title("Vitesse des voitures dans le looping")
plt.legend()
plt.show()
