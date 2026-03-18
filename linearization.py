import sympy as sp

m = sp.symbols('m', positive=True)

#translational velocity

u, v, w = sp.symbols('u v w', real=True)
p, q, r = sp.symbols('p q r', real=True)

Fx, Fy, Fz = sp.symbols('Fx Fy Fz', real=True)

V = sp.Matrix([u, v, w])
omega = sp.Matrix([p, q, r])
F = sp.Matrix([Fx, Fy, Fz])

dV = F/m - omega.cross(V)
dV

#rotational velocity

Ix, Iy, Iz = sp.symbols('Ix Iy Iz', positive=True)
Mx, My, Mz = sp.symbols('Mx My Mz', real=True)

I = sp.diag(Ix, Iy, Iz)
M = sp.Matrix([Mx, My, Mz])

domega = I.inv() * (M - omega.cross(I*omega))
domega


#Euler angles

phi, theta, psi = sp.symbols('phi theta psi', real=True)

T = sp.Matrix([
    [1, sp.sin(phi)*sp.tan(theta),  sp.cos(phi)*sp.tan(theta)],
    [0, sp.cos(phi),               -sp.sin(phi)],
    [0, sp.sin(phi)/sp.cos(theta),  sp.cos(phi)/sp.cos(theta)]
])

euler_dot = T * omega
euler_dot

x = sp.Matrix([u, v, w, p, q, r, phi, theta, psi])
f = sp.Matrix.vstack(dV, domega, euler_dot)

A = f.jacobian(x)

sp.pretty_print(A)
