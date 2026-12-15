import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

g = 9.81
rho = 1.23
d = 10                         

voitures = [
    ["Dodge Charger R/T",     1760, 5.1, 1.95, 1.35, 0.38, 0.1, 19.39, 3.62, 2.62, 0.462, False],
    ["Toyota Supra Mk IV",    1615, 5.0, 1.81, 1.27, 0.29, 0.1, 19.28, 3.66, 2.65, 0.460, False],
    ["Chevrolet Camaro",      1498, 5.3, 1.88, 1.30, 0.35, 0.1, 19.69, 3.54, 2.54, 0.462, True],
    ["Mazda RX-7 FD",         1385, 5.2, 1.75, 1.23, 0.28, 0.1, 19.58, 3.58, 2.57, 0.461, True],
    ["Nissan Skyline R34",    1540, 5.8, 1.79, 1.36, 0.34, 0.1, 20.44, 3.38, 2.36, 0.462, True],
    ["Mitsubishi Lancer VII", 1600, 5.0, 1.81, 1.48, 0.28, 0.1, 19.27, 3.66, 2.65, 0.460, False],
]

t = np.arange(0, 2, 0.001)

couleurs = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]

plt.figure()

for voiture, couleur in zip(voitures, couleurs):
    nom, m, aM, largeur, hauteur, Cx, mu, v0, t_pente, t_looping, t_saut, passe_ravin = voiture
    S = largeur * hauteur
    k = 0.5 * rho * S * Cx

    def der(Y, t):
        x = Y[0]
        v = Y[1]
        derive = aM - mu * g - (k / m) * v**2
        return [v, derive]

    Y = odeint(der, [0, v0], t)       
    x = Y[:, 0]
    v = Y[:, 1]

    i = np.argmax(x >= d)           
    t_fin = t[i]
    t_total = t_pente + t_looping + t_saut + t_fin

    print(nom)
    print("   Temps sur la fin de piste :", round(t_fin, 2), "s")
    print("   Vitesse à l'arrivée       :", round(v[i], 2), "m/s")
    if passe_ravin:
        print("   Temps total du circuit    :", round(t_total, 2), "s")
        if t_total < 8:
            print("   -> Moins de 8 s : la voiture bat Owen Shaw")
        else:
            print("   -> Plus de 8 s : la voiture perd la course")
    else:
        print("   Temps total théorique     :", round(t_total, 2), "s")
        print("   -> Mais la voiture tombe dans le ravin : elle ne finit pas la course")

    if passe_ravin:
        plt.plot(t[:i+1], v[:i+1], color=couleur, label=nom)

plt.grid()
plt.xlabel("Temps (en s)")
plt.ylabel("Vitesse (en m/s)")
plt.title("Vitesse des voitures qui franchissent le ravin sur la fin de piste")
plt.legend(fontsize=8)
plt.show()
