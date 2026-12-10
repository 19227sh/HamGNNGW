import scipy.sparse as sp
from itertools import product, islice
from functools import partial
import pathlib
import numpy as np
import os
import re
import struct
import tarfile
from typing import Iterable, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed


__version__ = "v20250213"

HA2EV = 27.21138602
MPC_PREC_ACCEPT = 15
# Names of input files
FN_FORMATS = {
    # DFT XC matrix in KS space
    "xc": "xc_matr_spin_{ispin:d}_kpt_{ikpt:06d}.csc",
    # Fock exchange matrix in KS space
    "exx": "exact_x_matr_spin_{ispin:d}_kpt_{ikpt:06d}.csc",
    # GW correlation self-energy matrix in KS space
    "sigc": "Sigmac_matr_spin_{ispin}_kpt_{ikpt:06d}_freq_{ifreq:03d}.csc",
    # Hamiltonian in NAO basis
    "H": "H_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
    # Eigenvectors
    "C": "C_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
    # Overlap
    "S": "S_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
}


def get_filename(tag, ispin, ikpt, ifreq=None):
    """get file name"""
    if tag in ["sigc",]:
        if ifreq is None:
            raise ValueError("ifreq should not be None for sigc")
        return FN_FORMATS[tag].format(ispin=ispin + 1, ikpt=ikpt + 1, ifreq=ifreq + 1)
    return FN_FORMATS[tag].format(ispin=ispin + 1, ikpt=ikpt + 1)


def read_elsi_from_tar(fn, tar, dirname_targz, toarray, verbose):
    """Read a single file from tar archive and convert to CSC format."""
    try:
        if verbose:
            print(f"Loading {fn}")
        data = tar.extractfile(f"{dirname_targz}/{fn}").read()
        return convert_elsi_bytes_to_csc(data, toarray=toarray)
    # File is not in the opened tar
    except KeyError:
        return None


def chunked_iterable(iterable, chunk_size):
    """Yield successive chunk_size-sized chunks from iterable."""
    iterator = iter(iterable)
    while chunk := list(islice(iterator, chunk_size)):
        yield chunk


def extract_and_process_chunk(fns_chunk, fn_targz, dirname_targz, suffix_targz, toarray, verbose):
    """Each worker opens the tarball once, extracts multiple files, and processes them."""
    results = []
    fn_targz = pathlib.Path(fn_targz)

    with tarfile.open(fn_targz.with_suffix(suffix_targz), "r:gz") as tar:
        for index, fn in fns_chunk:
            try:
                if verbose:
                    print(f"Worker extracting: {fn}")
                file_data = tar.extractfile(f"{dirname_targz}/{fn}").read()
                result = convert_elsi_bytes_to_csc(file_data, toarray=toarray)
            except (KeyError, FileNotFoundError):
                result = None  # File not found
            results.append((index, result))  # Store index along with result

    return results


def extract_and_process_files_parallel(*fns,
                                       fn_targz,
                                       dirname_targz,
                                       suffix_targz,
                                       toarray,
                                       verbose,
                                       n_workers=None):
    """Distribute `fns` across workers, ensuring each worker opens the tarball once."""
    if dirname_targz is None:
        dirname_targz = os.path.basename(fn_targz)

    # Assign an index to each filename
    indexed_fns = list(enumerate(fns))

    # Determine number of workers and chunk size
    # n_workers = n_workers or max(1, os.cpu_count() // 2)
    n_workers = n_workers or os.cpu_count()
    chunk_size = max(1, len(fns) // (2 * n_workers))  # Balance workload

    # Debugging: Ensure all files are accounted for
    expected_files = len(fns)
    processed_files = 0

    # Process in chunks using submit (instead of map)
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_chunk = {
            executor.submit(extract_and_process_chunk, chunk, fn_targz, dirname_targz, suffix_targz, toarray, verbose):
            chunk
            for chunk in chunked_iterable(indexed_fns, chunk_size)
        }

        for future in as_completed(future_to_chunk):
            try:
                chunk_results = future.result()
                results.extend(chunk_results)
                processed_files += len(chunk_results)
            except Exception as e:
                print(f"Error processing chunk: {e}")

    # Ensure we processed all files
    if processed_files != expected_files:
        print(f"Warning: Expected {expected_files} files, but processed {processed_files}")

    # Flatten results and sort by original index
    sorted_results = sorted(results, key=lambda x: x[0])  # Sort by original index

    # Extract only processed data in correct order
    return [result for _, result in sorted_results]


def read_elsi_to_csc_multiple_fn(*fns,
                                 fn_targz=None,
                                 dirname_targz=None,
                                 suffix_targz=".tar.gz",
                                 toarray=True,
                                 verbose=False,
                                 concurrent=True):
    """If fn in fns is not found, None will be append to the list returned"""
    if concurrent:
        if fn_targz is None:
            # Parallelize direct file reading with indexed tracking
            indexed_fns = list(enumerate(fns))
            with ProcessPoolExecutor() as executor:
                results = list(
                    executor.map(
                        lambda fn_tuple:
                        (fn_tuple[0], open(fn_tuple[1], "rb").read()
                         if os.path.exists(fn_tuple[1]) else None),
                        indexed_fns))

            # Sort results back to original order
            sorted_results = sorted(results, key=lambda x: x[0])
            return [convert_elsi_bytes_to_csc(data, toarray=toarray) if data else None for _, data in sorted_results]

        else:
            # Parallelize tarball extraction with chunking
            return extract_and_process_files_parallel(
                *fns,
                fn_targz=fn_targz,
                dirname_targz=dirname_targz,
                suffix_targz=suffix_targz,
                toarray=toarray,
                verbose=verbose)

    results = []
    if fn_targz is None:
        for fn in fns:
            try:
                mat = open(fn, "rb")
                data = mat.read()
                mat.close()
                results.append(convert_elsi_bytes_to_csc(data, toarray=toarray))
            except FileNotFoundError:
                results.append(None)
    else:
        if dirname_targz is None:
            dirname_targz = os.path.basename(fn_targz)
        fn_targz = pathlib.Path(fn_targz)
        with tarfile.open(fn_targz.with_suffix(suffix_targz), "r:gz") as tar:
            if verbose:
                print("Opening {}".format(fn_targz.with_suffix(suffix_targz)))
            for fn in fns:
                results.append(read_elsi_from_tar(fn, tar, dirname_targz, toarray, verbose))
    return results


def read_elsi_to_csc(fn, fn_targz=None, dirname_targz=None, suffix_targz="tar.gz", toarray=True):
    if fn_targz is None:
        mat = open(fn, "rb")
        data = mat.read()
        mat.close()
    else:
        if dirname_targz is None:
            dirname_targz = os.path.basename(fn_targz)
        with tarfile.open(fn_targz + "." + suffix_targz, "r:gz") as tar:
            data = tar.extractfile(dirname_targz + "/" + fn).read()
    return convert_elsi_bytes_to_csc(data, toarray=toarray)


def convert_elsi_bytes_to_csc(data, toarray: bool = True):
    """Read ELSI CSC file into Scipy sparse matrix format"""

    # Get header
    start, end = 0, 128
    header = struct.unpack("l" * 16, data[start:end])
    # print(header)

    # Number of basis functions (matrix size)
    n_basis = header[3]

    # Total number of non-zero elements
    nnz = header[5]

    # Get column pointer
    start, end = end, end + n_basis * 8
    col_ptr = struct.unpack("l" * n_basis, data[start:end])
    # print(col_ptr)
    col_ptr += (nnz + 1, )
    col_ptr = np.array(col_ptr)

    # Get row index
    start, end = end, end + nnz * 4
    row_idx = struct.unpack("i" * nnz, data[start:end])
    row_idx = np.array(row_idx)

    if header[2] == 0:
        # Real case
        start, end = end, end + nnz * 8
        nnz_val = struct.unpack("d" * nnz, data[start:end])
    else:
        # Complex case
        start, end = end, end + nnz * 16
        nnz_val = struct.unpack("d" * nnz * 2, data[start:end])
        nnz_val_real = np.array(nnz_val[0::2])
        nnz_val_imag = np.array(nnz_val[1::2])
        nnz_val = nnz_val_real + 1j * nnz_val_imag

    nnz_val = np.array(nnz_val)
    # print(nnz_val)

    # Change convention of beginning index
    for i_val in range(nnz):
        row_idx[i_val] -= 1

    for i_col in range(n_basis + 1):
        col_ptr[i_col] -= 1

    # print(header)
    # print(col_ptr+1)
    # print(row_idx+1)
    # print(nnz_val)
    csc = sp.csc_matrix((nnz_val, row_idx, col_ptr), shape=(n_basis, n_basis))
    if toarray:
        return csc.toarray()
    return csc


def can_be_transformed_by_eigenvector(mat1, c1, mat2, c2, inverse=False):
    if inverse:
        rot1 = np.conjugate(c1.T) @ mat1 @ c1
        rot2 = np.conjugate(c2.T) @ mat2 @ c2
    else:
        rot1 = c1 @ mat1 @ np.conjugate(c1.T)
        rot2 = c2 @ mat2 @ np.conjugate(c2.T)
    return np.allclose(rot1, rot2)


def is_unitary(U):
    """检查矩阵U是否为酉矩阵"""
    return np.allclose(np.eye(U.shape[0]), U.conj().T @ U) and np.allclose(np.eye(U.shape[0]), U @ U.conj().T)


def is_diagonal_matrix(matrix, atol=1e-6):
    """检查矩阵是否为对角矩阵"""
    if matrix.shape[0] != matrix.shape[1]:
        return False  # 矩阵必须是方阵

    # 创建一个与输入矩阵相同形状的布尔矩阵，对角线元素为False，其他元素为True
    off_diagonal_mask = np.ones(matrix.shape, dtype=bool)
    np.fill_diagonal(off_diagonal_mask, False)

    # 检查所有非对角线元素是否为0
    return np.allclose(matrix[off_diagonal_mask], 0.0, atol=atol)


def can_be_transformed_by_unitary(A, B):
    """检查矩阵A是否可以通过酉变换转换为矩阵B"""
    if A.shape != B.shape or A.shape[0] != A.shape[1]:
        return False  # 矩阵必须是相同大小的方阵

    try:
        U = np.linalg.inv(A) @ B  # 计算变换矩阵U
        return is_unitary(U)  # 检查U是否为酉矩阵
    except np.linalg.LinAlgError:
        return False  # 如果A不可逆，则不能通过酉变换


def read_aims_state_limits(aimsout: str = "aims.out"):
    with open(aimsout, 'r') as h:
        lines = h.readlines()
    lb = None
    ub = None
    for l in lines:
        if l.startswith("  Actual lower/upper states to compute self-energy:"):
            lb, ub = map(int, l.split()[-2:])
            # convert starting index to 0
            lb -= 1
            break
    if lb is None or ub is None:
        raise ValueError("Not a periodic GW calculation")
    return lb, ub


def get_chemical_potential(aimsout: str = "aims.out", unit: str = "ev"):
    """Get chemical potential, used for reference in analytic continuation

    Args:
        aimsout (str): aims output file
        unit (str): unit for output

    Returns:
        float, last chemical potential printed in FHIaims output, in eV

    Caveat:
        not tested for nspins=2
    """
    chempot = None
    with open(aimsout, 'r') as h:
        for l in h.readlines():
            if l.startswith("  | Chemical Potential"):
                chempot = float(l.split()[-2])
    if unit.lower() == "ha":
        chempot /= HA2EV
    return chempot


# def can_be_similar_transformed(A, B):
#     """检查矩阵A是否可以通过相似变换转换为矩阵B"""
#     if A.shape != B.shape or A.shape[0] != A.shape[1]:
#         return False  # 矩阵必须是相同大小的方阵
#
#     # 独立计算A和B的特征值和特征向量
#     eig_vals_A, eig_vecs_A = np.linalg.eig(A)
#     eig_vals_B, eig_vecs_B = np.linalg.eig(B)
#
#     # 尝试为A的每个特征值找到最接近的B的特征值
#     P = np.zeros_like(A, dtype=A.dtype)
#     for i, val_A in enumerate(eig_vals_A):
#         # 找到与A的特征值最接近的B的特征值
#         idx = np.argmin(np.abs(eig_vals_B - val_A))
#         if np.isclose(val_A, eig_vals_B[idx]):
#             P[:, i] = eig_vecs_B[:, idx]
#         else:
#             return False  # 如果没有找到接近的特征值，矩阵不相似
#
#     # 检查是否存在满足相似性条件的P矩阵
#     return np.allclose(A, P @ B @ np.linalg.inv(P))


def read_self_energy_binary(filename: str = "self_energy_grid.dat"):
    mat = open(filename, "rb")
    data = mat.read()
    mat.close()

    header = struct.unpack("i" * 4, data[:16])
    nspin, nkpts, nstates, nfreq = header

    omega_imag = struct.unpack('d' * nfreq, data[16: 16 + 8 * nfreq])
    # data commented out as this task only need frequencies
    # data = struct.unpack('d' * nspin * nkpts * nstates * nfreq * 2,
    #                      data[16 * nfreq * 2:16 * nfreq * (2 + nspin * nkpts * nstates)])
    # convert to numpy array
    omega_imag = np.array(omega_imag)
    # data = np.array(data[0::2]) + np.array(data[1::2]) * 1.0j
    # data = np.reshape(data, (nspin, nkpts, nstates, nfreq))
    return omega_imag


def get_pade_params(freq, selfe, n_par):
    """Given the frequency points `freq` and the self-energy matrix elements on them, calculate the Pade approximants

    Args:
        freq (1d-array): frequencies on real-axis
        selfe (1d-array): correlation self-energy matrix elements
        n_par (int): number of Pade parameters

    Returns:
        1d-array, frequencies on which the data are used in Pade fitting
        1d-array, Pade parameters
    """
    import mpmath
    from mpmath import mpc, mpf, nstr

    CONE = mpc(1, 0)
    n_freq = len(freq)
    assert len(selfe) == n_freq
    assert n_par > 1 and n_par <= n_freq

    # convert to mpc
    freq = np.array([mpc(mpf("0.0"), mpf(nstr(f, MPC_PREC_ACCEPT))) for f in freq], dtype=mpmath.mpc)
    selfe = np.array([mpc(mpf(nstr(se.real, MPC_PREC_ACCEPT)),
                          mpf(nstr(se.imag, MPC_PREC_ACCEPT))) for se in selfe], dtype=mpmath.mpc)

    xtmp = []
    ytmp = []
    n_step = n_freq // (n_par - 1)
    i_dat = 0
    for i_par in range(n_par - 1):
        xtmp.append(freq[i_dat])
        ytmp.append(selfe[i_dat])
        i_dat += n_step
    xtmp.append(freq[-1])
    ytmp.append(selfe[-1])

    xtmp = np.array(xtmp, dtype=mpmath.mpc)
    ytmp = np.array(ytmp, dtype=mpmath.mpc)
    g_func = np.zeros((n_par, n_par), dtype=mpmath.mpc)
    for i_par in range(n_par):
        g_func[i_par, 0] = ytmp[i_par]
    for i_par in range(1, n_par):
        for i_dat in range(i_par, n_par):
            g_func[i_dat][i_par] = (
                g_func[i_par - 1, i_par - 1] - g_func[i_dat, i_par - 1]) / (
                    (xtmp[i_dat] - xtmp[i_par - 1]) * g_func[i_dat, i_par - 1])

    omega_par = xtmp

    return omega_par, np.diag(g_func)


def get_real_selfe(freq, omega_par, pars, ref, prec_accept=MPC_PREC_ACCEPT):
    """Given Pade parameters, calculate the self-energy at frequences `freq`.

    ref should be chemical potential in Hartree unit
    """
    import mpmath
    from mpmath import mpc, mpf, nstr

    CONE = mpc(1, 0)
    shift_imag = 0
    if isinstance(freq, Iterable):
        if isinstance(freq, str):
            raise ValueError("freq should not be string")
        freq_arr = np.array(freq, dtype=np.cdouble)
    else:
        freq_arr = np.array([freq,], dtype=np.cdouble)
    freq_mpc = np.array([mpc(nstr(f.real - ref, prec_accept),
                             nstr(mpf(f.imag) + mpf(shift_imag), prec_accept)) for f in freq_arr])
    selfe = []
    npar = len(pars)
    for f in freq_mpc:
        gtmp = mpc(1, 0)
        for ipar in range(npar - 1, 0, -1):
            gtmp = CONE + pars[ipar] * (f - omega_par[ipar - 1]) / gtmp
        selfe.append(pars[0] / gtmp)
    # convert to numpy
    selfe = np.array([float(nstr(se.real, prec_accept)) + 1.0j * float(nstr(se.imag, prec_accept)) for se in selfe])
    if isinstance(freq, Iterable):
        return selfe
    else:
        return selfe[0]


def solve_qpe(omega_pars, pars, chemical_potential, vxc, eks, exx):
    """Solve quasi-particle equation to get quasi-particle energy for a specific state, using AC

    Implemented using scipy find root
    """
    from scipy.optimize import root_scalar

    def f(x):
        return eks.real - vxc.real + exx.real + get_real_selfe(x, omega_pars, pars, chemical_potential).real - x

    eqp = root_scalar(f, x0=eks.real)
    sigc = eqp.root - (eks.real - vxc.real + exx.real)
    is_converged = eqp.flag == "converged"
    return is_converged, eqp.root, sigc


def get_n_freq(fn: str = "control.in"):
    """get the number of frequency points from control file"""
    with open(fn, 'r') as h:
        lines = h.readlines()
    for l in lines:
        if l.strip().startswith("frequency_points"):
            return int(l.split()[1])
    raise ValueError("Invalid control.in, check your input for keyword frequency_points")


def get_k_points(aimsout: str = "aims.out"):
    """Get k points from aims output"""
    kptline = re.compile(r'^  \| k-point:\s+(\d+) at' + r'\s+(-?[\d\.]+)' * 3 + '  , weight:' + r'\s+([\d\.]+)(\\n)?$')

    kgrids = None
    kpts = []
    with open(aimsout, 'r') as h:
        lines = h.readlines()
    for l in lines:
        if l.strip().startswith("k_grid"):
            kgrids = list(map(int, l.split()[1:4]))
            break
    for l in lines:
        m = kptline.match(l)
        if m:
            kpts.append([*map(float, (m.group(i) for i in range(2, 5)))])
    return kgrids, np.array(kpts)


def get_quasiparticle_energies(aimsout: str = "aims.out"):
    """Get quasi-particle energies from aims standard output"""
    eqpline = re.compile(r'^\s*(\d+)' + r'\s+(-?[\d\.]+)' * 6 + r'(\\n)?$')
    kptline = re.compile(r'^  K_point\s+(\d+)\s+:' + r'\s+(-?[\d\.]+)' * 3 + r'(\\n)?$')
    kpts = []

    with open(aimsout, 'r') as h:
        lines = h.readlines()

    st = None
    ed = None
    for i, l in enumerate(lines):
        if l.strip().startswith("GW quasi-particle energy levels"):
            st = i
        if l.strip().startswith("DFT/Hartree-Fock") \
                or l.strip().startswith("Valence band maximum (VBM) from the GW") \
                or l.strip().startswith("Spin-up valence band maximum"):
            ed = i
    if st is None or ed is None:
        raise ValueError("The standard output file is not complte, FHI-aims did not finish")

    lines = lines[st:ed]

    istates = []
    array = []
    for l in lines:
        m = eqpline.match(l)
        if m:
            istates.append(int(m.group(1)))
            array.append(float(m.group(7)))
        m = kptline.match(l)
        if m:
            kpts.append([*map(float, (m.group(i) for i in range(2, 5)))])
    array = np.array(array)
    nstates_gw = istates[-1] - istates[0] + 1
    kpts = np.array(kpts)
    nkpts = len(kpts)
    return array.reshape(-1, nkpts, nstates_gw)


def get_n_basis(aimsout: str = "aims.out"):
    """get number of basis functions from aims output"""
    n_basis = None
    with open(aimsout, 'r') as h:
        for l in h.readlines():
            if l.startswith("  | Total number of basis functions :"):
                n_basis = int(l.split()[-1])
                break
    return n_basis


def get_geometry(aimsout: str = "aims.out"):
    """Get the lattice vectors and internal positions (fractional) from aims output file"""
    with open(aimsout, 'r') as h:
        lines = h.readlines()

    natoms = None
    atoms = None
    for i, l in enumerate(lines):
        if l.startswith("  The structure contains"):
            natoms = int(l.split()[3])
            latt = [list(map(float, x.split()[1:4])) for x in lines[i + 4:i + 7]]
            atoms = [x.split()[1:] for x in lines[i + natoms + 22: i + 2 * natoms + 22]]
            break
    posi = [list(map(float, x[0:3])) for x in atoms]
    atom = [x[3] for x in atoms]

    latt = np.array(latt)
    posi = np.array(posi)
    atom = np.array(atom)
    return latt, posi, atom


def get_nao_matrix(overlap, eigenvec, mat_ks):
    """Rotate matrix in Kohn-Sham space to NAO space"""
    n_ks = np.shape(mat_ks)[0]
    n_nao = np.shape(overlap)[0]
    if n_ks != n_nao:
        raise ValueError("n_ks != n_nao, increase state_upper_limit!")
    mat_nao = overlap @ eigenvec @ mat_ks @ np.conjugate(eigenvec.T) @ overlap
    return mat_nao


def get_ks_matrix(eigenvec, mat_nao):
    """Rotate matrix in Kohn-Sham space to NAO space"""
    mat_ks = np.conjugate(eigenvec.T) @ mat_nao @ eigenvec
    return mat_ks


def get_bvk_nearest(latt, period, atom1, atom2):
    """

    Args:
        latt : lattice vectors
        period : BvK period
        atom1, atom2 : fractional coordinates

    Returns:
        BvK cells, distances between atom1 and atom2 in these cells (in ascending order)
    """
    assert (len(np.shape(latt)) == 2)
    assert (len(latt) == 3)
    assert (len(period) == 3)
    period = np.array(period)
    st = - period // 2

    shifts = np.array(list(product([-1, 0, 1], [-1, 0, 1], [-1, 0, 1]))) * period

    rdist = []

    for r1, r2, r3 in product(*[range(st[i], st[i] + period[i]) for i in range(3)]):
        rall = np.array([r1, r2, r3]) + shifts
        rall_atom = rall + atom2 - atom1
        distance = np.linalg.norm(rall_atom @ latt, axis=1, ord=2)
        rmin = np.argmin(distance)
        rdist.append((*rall[rmin], distance[rmin]))

    rdist = np.array(sorted(rdist, key=lambda x: x[-1]))
    return rdist[:, 0:3], rdist[:, 3]


class AimsBasis:

    def __init__(self, basis_indices: List[Tuple[str, int, int, int, int]]):
        self._basis_indices = basis_indices
        self._kind = [x[0] for x in basis_indices]
        self._a_n_l_m = np.array([[x[1] - 1, *x[2:5]] for x in basis_indices])
        self._n_atom = np.max(self._a_n_l_m[:, 0]) + 1

        _atom_ranges = [[] for i in range(self._n_atom)]
        for i, anlm in enumerate(self._a_n_l_m):
            _atom_ranges[anlm[0]].append(i)
        self._atom_ranges = tuple(tuple(x) for x in _atom_ranges)

    def get_n_basis(self):
        return len(self._basis_indices)

    def get_n_atom(self):
        return self._n_atom

    def get_basis_atom(self, i_basis: int):
        return self._a_n_l_m[i_basis][0]

    def get_basis_l(self, i_basis: int):
        return self._a_n_l_m[i_basis][2]

    def get_basis_m(self, i_basis: int):
        return self._a_n_l_m[i_basis][3]

    def get_atom_range(self, i_atom):
        return self._atom_ranges[i_atom]

    def get_atom_lim(self, i_atom):
        return self._atom_ranges[i_atom][0], self._atom_ranges[i_atom][-1]

    @classmethod
    def from_out(cls, path_bi: str = "basis-indices.out"):
        with open(path_bi, 'r') as h:
            lines = h.readlines()[2:]
        basis_indices = []
        for l in lines:
            x = l.split()
            basis_indices.append((x[1], int(x[2]), int(x[3]), int(x[4]), int(x[5])))
        return cls(basis_indices)

# def pade(omega, data, npar, freq_real, ref=0, omega_fit=None):
#     """Reimplementation of Pade analytic continuation. All in Ha unit"""
#     omega_par, pars = get_pade_params(omega, data, npar)
#     selfe = get_real_selfe(freq_real, omega_par, pars, ref=ref)
#     if omega_fit is not None:
#         selfe_fit = get_real_selfe(omega_fit * 1.0j, omega_par, pars, 0, None)
#         return selfe, selfe_fit
#     else:
#         return selfe
