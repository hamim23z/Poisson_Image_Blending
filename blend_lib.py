import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from numba import njit

def load_setup(path="outputs/setup.npz"):
    d = np.load(path)
    return d["S"], d["T"], d["M"], d["naive"]

def build_A_b(S, T, M, c):
    """One equation per masked pixel for color channel c. Returns A, b, and pixel coordinates."""
    ys, xs = np.nonzero(M); N = len(ys)
    idx = -np.ones(M.shape, dtype=int); idx[ys, xs] = np.arange(N)
    rows, cols, vals = [], [], []
    b = np.zeros(N)
    for i, (y, x) in enumerate(zip(ys, xs)):
        rows.append(i); cols.append(i); vals.append(4.0)
        b[i] += 4 * S[y, x, c]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            qy, qx = y + dy, x + dx
            b[i] -= S[qy, qx, c]
            if M[qy, qx]:
                rows.append(i); cols.append(idx[qy, qx]); vals.append(-1.0)
            else:
                b[i] += T[qy, qx, c]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    return A, b, ys, xs

def rel_res(A, x, b):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)



#step 4
def jacobi(A, b, tol=1e-6, maxit=100000):
    d = A.diagonal(); R = (A - sp.diags(d)).tocsr()
    x = np.zeros_like(b); hist = []; nb = np.linalg.norm(b)
    for k in range(maxit):
        x = (b - R @ x) / d
        r = np.linalg.norm(b - A @ x) / nb
        hist.append(r)
        if r < tol:
            break
    return x, hist

@njit(cache=True)
def _sweep(indptr, indices, data, b, x, omega):
    for i in range(len(b)):
        sigma = 0.0; diag = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if j == i:
                diag = data[k]
            else:
                sigma += data[k] * x[j]
        x[i] = (1.0 - omega) * x[i] + omega * (b[i] - sigma) / diag

def sor(A, b, omega=1.0, tol=1e-6, maxit=100000):     # omega = 1.0 is Gauss-Seidel
    A = A.tocsr(); x = np.zeros_like(b); hist = []; nb = np.linalg.norm(b)
    for k in range(maxit):
        _sweep(A.indptr, A.indices, A.data, b, x, omega)
        r = np.linalg.norm(b - A @ x) / nb
        hist.append(r)
        if r < tol:
            break
    return x, hist

def cg_solve(A, b, tol=1e-6, maxit=100000):
    hist = []; nb = np.linalg.norm(b)
    def cb(xk):
        hist.append(np.linalg.norm(b - A @ xk) / nb)
    try:
        x, info = cg(A, b, rtol=tol, maxiter=maxit, callback=cb)
    except TypeError:                                  # older SciPy uses tol=
        x, info = cg(A, b, tol=tol, maxiter=maxit, callback=cb)
    return x, hist



#step 5
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from scipy.sparse.linalg import eigsh, spsolve

POLY200 = [(85,38),(105,40),(122,52),(132,72),(130,95),(122,115),(110,135),
           (98,152),(95,164),(66,164),(62,152),(50,135),(38,118),(28,100),
           (24,78),(32,58),(52,44),(70,38)]

def make_problem(H, src_path="images/source_balloon.png", tgt_path="images/target_sky.png", margin=20):
    """Balloon resized to height H, mask scaled to match, placed in the top-right of the target."""
    img = Image.open(src_path).convert("RGB")
    s = H / 200
    w = round(round(img.width * 200 / img.height) * s)
    src = np.asarray(img.resize((w, H), Image.LANCZOS), dtype=float)
    tgt = np.asarray(Image.open(tgt_path).convert("RGB"), dtype=float)
    m_img = Image.new("L", (w, H), 0)
    ImageDraw.Draw(m_img).polygon([(x * s, y * s) for x, y in POLY200], fill=255)
    mask = binary_dilation(np.asarray(m_img) > 0, iterations=max(1, round(4 * s)))
    oy, ox = margin, tgt.shape[1] - w - margin
    S = np.zeros_like(tgt); M = np.zeros(tgt.shape[:2], dtype=bool)
    S[oy:oy+H, ox:ox+w] = src
    M[oy:oy+H, ox:ox+w] = mask
    return S, tgt, M

def extreme_eigs(A):
    """Smallest and largest eigenvalue of the symmetric matrix A."""
    lmax = eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    lmin = eigsh(A.tocsc(), k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
    return lmin, lmax