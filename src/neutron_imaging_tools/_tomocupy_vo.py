#!/usr/bin/env python
# -*- coding: utf-8 -*-

# *************************************************************************** #
#                  Copyright © 2022, UChicago Argonne, LLC                    #
#                           All Rights Reserved                               #
#                         Software Name: Tomocupy                             #
#                     By: Argonne National Laboratory                         #
#                                                                             #
#                           OPEN SOURCE LICENSE                               #
#                                                                             #
# Redistribution and use in source and binary forms, with or without          #
# modification, are permitted provided that the following conditions are met: #
#                                                                             #
# 1. Redistributions of source code must retain the above copyright notice,   #
#    this list of conditions and the following disclaimer.                    #
# 2. Redistributions in binary form must reproduce the above copyright        #
#    notice, this list of conditions and the following disclaimer in the      #
#    documentation and/or other materials provided with the distribution.     #
# 3. Neither the name of the copyright holder nor the names of its            #
#    contributors may be used to endorse or promote products derived          #
#    from this software without specific prior written permission.            #
#                                                                             #
#                                                                             #
# *************************************************************************** #
#                               DISCLAIMER                                    #
#                                                                             #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS         #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT           #
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS           #
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT    #
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,      #
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED    #
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR      #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF      #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING        #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS          #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.                #
# *************************************************************************** #

"""Vo filter from the iPod TomoCuPy benchmark, with guarded zero denominators.

Upstream: https://github.com/tomography/tomocupy/blob/main/src/tomocupy/processing/remove_stripe.py
The filter receives a CUDA array ordered (angle, detector row, detector column).
"""

import cupy as cp
from cupyx.scipy.ndimage import binary_dilation, median_filter, uniform_filter1d


def _detect_stripe_batch(listdata, snr):
    """Batched version of _detect_stripe for 2D input [nz, ni]."""
    nz, numdata = listdata.shape
    listsorted = cp.sort(listdata, axis=1)[:, ::-1]
    xlist = cp.arange(numdata, dtype='float32')
    ndrop = int(0.25 * numdata)
    x = xlist[ndrop:-ndrop - 1]
    y = listsorted[:, ndrop:-ndrop - 1]
    n = x.size
    xm = float(x.mean())
    ym = y.mean(axis=1)                               # [nz]
    Sxy = (y * x).sum(axis=1) - n * ym * xm          # [nz]
    Sxx = float((x**2).sum() - n * xm**2)
    slope = Sxy / Sxx                                  # [nz]
    intercept = ym - slope * xm                        # [nz]
    numt1 = intercept + slope * xlist[-1]              # [nz]
    noiselevel = cp.clip(cp.abs(numt1 - intercept), 1e-6, None)  # [nz]
    val1 = cp.abs(listsorted[:, 0]  - intercept) / noiselevel    # [nz]
    val2 = cp.abs(listsorted[:, -1] - numt1)     / noiselevel    # [nz]
    listmask = cp.zeros((nz, numdata), dtype='float32')
    upper = (intercept + noiselevel * snr * 0.5)[:, None]        # [nz, 1]
    lower = (numt1    - noiselevel * snr * 0.5)[:, None]         # [nz, 1]
    listmask = cp.where((val1 >= snr)[:, None] & (listdata > upper),  1.0, listmask)
    listmask = cp.where((val2 >= snr)[:, None] & (listdata <= lower), 1.0, listmask)
    return listmask


# float32 ordered by its bit pattern reinterpreted as uint32: flip the sign
# bit for positives, invert everything for negatives. Carrying the position in
# the low half then makes one radix sort of uint64 do the work of argsort,
# which on these shapes goes through a comparison sort at about twice the cost.
# Two IEEE cases are not ordered by their bits the way a comparison sort orders
# them: -0.0 has the sign bit set yet equals +0.0, and a negative NaN would
# sort below everything instead of above it. Both are mapped to one key first.
_pack_key = cp.ElementwiseKernel(
    'float32 x, int32 n', 'uint64 out',
    '''
    unsigned int u = __float_as_uint(x);
    unsigned int k;
    if (x != x) k = 0xffffffffu;                    // every NaN sorts last
    else if (u == 0x80000000u) k = 0x80000000u;     // -0.0 reads as +0.0
    else k = (u >> 31) ? ~u : (u | 0x80000000u);
    out = ((unsigned long long)k << 32) | (unsigned long long)(i % n);
    ''', '_rs_pack_key')

_unpack_key = cp.ElementwiseKernel(
    'uint64 p', 'float32 val, int64 idx',
    '''
    unsigned int k = (unsigned int)(p >> 32);
    unsigned int u = (k >> 31) ? (k & 0x7fffffffu) : ~k;
    val = __uint_as_float(u);
    idx = (long long)(p & 0xffffffffu);
    ''', '_rs_unpack_key')


def _sort_with_ids3(x):
    """Sorted values along axis 2 and the positions they came from.

    Ties keep their original order, so this matches a stable argsort.
    """
    x = cp.ascontiguousarray(x, dtype='float32')
    packed = _pack_key(x, cp.int32(x.shape[2]))
    packed.sort(axis=2)
    return _unpack_key(packed)


def _unsort3(ids, vals):
    """Scatter vals back to the positions ids came from, along axis=2.

    The inverse permutation is implicit: out[ids[r]] = vals[r] in one pass,
    where gathering through an explicit inverse would take two.
    """
    if hasattr(cp, 'put_along_axis'):
        out = cp.empty_like(vals)
        cp.put_along_axis(out, ids, vals, axis=2)
        return out
    # cupy<13: argsort of a permutation is its inverse permutation
    return cp.take_along_axis(vals, cp.argsort(ids, axis=2), axis=2)


def _rs_sort3(tomo, size, dim):
    """Batched _rs_sort for 3D input [nproj, nz, ni]."""
    t = cp.transpose(tomo, (2, 1, 0))                              # [ni, nz, nproj]
    matsort_vals, ids = _sort_with_ids3(t)
    del t
    if dim == 1:
        matsort_vals = median_filter(matsort_vals, (size, 1, 1))
    else:
        matsort_vals = median_filter(matsort_vals, (size, 1, size))
    return cp.transpose(_unsort3(ids, matsort_vals), (2, 1, 0))


def _rs_large3(tomo, snr, size, drop_ratio=0.1, norm=True):
    """Batched _rs_large for 3D input [nproj, nz, ni]."""
    drop_ratio = max(min(drop_ratio, 0.8), 0)
    nproj, nz, ni = tomo.shape
    ndrop = int(0.5 * drop_ratio * nproj)
    # One sort yields both the ordered values and the positions they came
    # from. Normalization divides each nproj-column by a scalar, preserving
    # sort order, so ids stays valid after it.
    t = cp.transpose(tomo, (2, 1, 0))                              # [ni, nz, nproj]
    sortvals, ids = _sort_with_ids3(t)
    sinosort = cp.transpose(sortvals, (2, 1, 0))                   # [nproj, nz, ni]
    del t, sortvals
    sinosmooth = median_filter(sinosort, (1, 1, size))             # [nproj, nz, ni]
    list1 = cp.mean(sinosort[ndrop:nproj - ndrop], axis=0)        # [nz, ni]
    del sinosort
    list2 = cp.mean(sinosmooth[ndrop:nproj - ndrop], axis=0)      # [nz, ni]
    listfact = list1 / cp.where(list2 != 0, list2, 1)
    listfact = cp.where(list2 != 0, listfact, 1)                                       # [nz, ni]
    listmask = _detect_stripe_batch(listfact, snr)                # [nz, ni]
    listmask = binary_dilation(
        listmask, iterations=1,
        structure=cp.ones((1, 3), dtype=bool)).astype(listmask.dtype)
    if norm:
        tomo = tomo / listfact[None]
    sinosmooth_t = cp.ascontiguousarray(
        cp.transpose(sinosmooth, (2, 1, 0)))                       # [ni, nz, nproj]
    del sinosmooth
    sino_corrected = cp.transpose(
        _unsort3(ids, sinosmooth_t), (2, 1, 0))                    # [nproj, nz, ni]
    del sinosmooth_t, ids
    cp.copyto(tomo, sino_corrected, where=(listmask[None] > 0.0))
    return tomo


def _rs_dead3(tomo, snr, size, norm=True):
    """Batched _rs_dead for 3D input [nproj, nz, ni]."""
    tomo = cp.copy(tomo)
    nproj, nz, ni = tomo.shape
    sinosmooth = uniform_filter1d(tomo, 10, axis=0)
    listdiff = cp.sum(cp.abs(tomo - sinosmooth), axis=0)          # [nz, ni]
    listdiffbck = median_filter(listdiff, (1, size))               # [nz, ni]
    listfact = listdiff / cp.where(listdiffbck != 0, listdiffbck, 1)
    listfact = cp.where(listdiffbck != 0, listfact, 1)                              # [nz, ni]
    listmask = _detect_stripe_batch(listfact, snr)                 # [nz, ni]
    listmask = binary_dilation(
        listmask, iterations=1,
        structure=cp.ones((1, 3), dtype=bool)).astype(listmask.dtype)
    listmask[:, 0:2] = 0.0
    listmask[:, -2:] = 0.0
    for m in range(nz):
        listx = cp.where(listmask[m] < 1.0)[0]
        listxmiss = cp.where(listmask[m] > 0.0)[0]
        if len(listxmiss) > 0:
            matz = tomo[:, m, listx]
            ids = cp.searchsorted(listx, listxmiss)
            tomo[:, m, listxmiss] = (
                matz[:, ids - 1] +
                (listxmiss - listx[ids - 1]) *
                (matz[:, ids] - matz[:, ids - 1]) /
                (listx[ids] - listx[ids - 1]))
    if norm:
        tomo = _rs_large3(tomo, snr, size)
    return tomo


def remove_all_stripe(tomo,
                      snr=3,
                      la_size=61,
                      sm_size=21,
                      dim=1):
    """
    Remove all types of stripe artifacts from sinogram using Nghia Vo's
    approach :cite:`Vo:18` (combination of algorithm 3,4,5, and 6).

    Parameters
    ----------
    tomo : ndarray
        3D tomographic data.
    snr  : float
        Ratio used to locate large stripes.
        Greater is less sensitive.
    la_size : int
        Window size of the median filter to remove large stripes.
    sm_size : int
        Window size of the median filter to remove small-to-medium stripes.
    dim : {1, 2}, optional
        Dimension of the window.

    Returns
    -------
    ndarray
        Corrected 3D tomographic data.
    """
    tomo = _rs_dead3(tomo, snr, la_size)
    tomo = _rs_sort3(tomo, sm_size, dim)
    return tomo
