import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt


g = 9.81
rho = 1.23
d = 31                         
sin_a = 2 / 31
cos_a = np.sqrt(1 - sin_a**2)


voitures = [
    ["Dodge Charger R/T",     1760, 5.1, 1.95, 1.35, 0.38, 0.1],
    ["Toyota Supra Mk IV",    1615, 5.0, 1.81, 1.27, 0.29, 0.1],
    ["Chevrolet Camaro",      1498, 5.3, 1.88, 1.30, 0.35, 0.1],
    ["Mazda RX-7 FD",         1385, 5.2, 1.75, 1.23, 0.28, 0.1],
    ["Nissan Skyline R34",    1540, 5.8, 1.79, 1.36, 0.34, 0.1],
    ["Mitsubishi Lancer VII", 1600, 5.0, 1.81, 1.48, 0.28, 0.1],
]

t = np.arange(0, 6, 0.001)

plt.figure()

for voiture in voitures:
    nom, m, aM, largeur, hauteur, Cx, mu = voiture
    S = largeur * hauteur
    k = 0.5 * rho * S * Cx

    
    def der(Y, t):
        x = Y[0]
        v = Y[1]
        derive = aM + g * (sin_a - mu * cos_a) - (k / m) * v**2
        return [v, derive]

    Y = odeint(der, [0, 0], t)
    x = Y[:, 0]
    v = Y[:, 1]

    
    i = np.argmax(x >= d)

    print(nom, ": t =", round(t[i], 2), "s   v =", round(v[i], 2), "m/s")
    plt.plot(t[:i+1], v[:i+1], label=nom)

plt.grid()
plt.xlabel("Temps (en s)")
plt.ylabel("Vitesse (en m/s)")
plt.title("Vitesse des voitures sur la piste d'élan")
plt.legend()
plt.show()
