"""p-Multigrid preconditioner for shallow-water equations"""

import numpy
import scipy.special as sp
import torch
from scipy.interpolate import BarycentricInterpolator
from .preconditioner import Preconditioner
from torch import Tensor
from typing import Callable
from numpy.typing import NDArray
from .registry import PreconditionerContext, register_preconditioner
from ..solvers import fgmres

class Multigrid(Preconditioner):
    """
    p-Multigrid preconditioner with GMRES coarse-grid solve and multiple 
    smoother options.
    """

    def __init__(self, rhs, dtype, shape: tuple, param, rhs_coarse=None) -> None:
        super().__init__(dtype, shape, param)
        self.rhs = rhs
        self.rhs_coarse = rhs_coarse.full
        self.inverse = None
        self.fine_solpts = int(numpy.sqrt(self.rhs.shape[-1]))
        self.coarse_solpts = self.fine_solpts - 2
        self.A: Callable[[Tensor], Tensor] | None = None
        self.device = getattr(param, "device", torch.device("cpu"))

    def prepare(self, state: Tensor, alpha: float, beta: float) -> None:
        rhs = self.rhs.double_precision_rhs()
        rhs_coarse = self.rhs_coarse.double_precision_rhs()

        base = state.to(torch.float64).reshape(rhs.shape)
        state_coarse = self.interpolate(
            state=state.reshape(3, self.rhs.shape[1], self.rhs.shape[1], self.fine_solpts**2),
            source_solpts=self.fine_solpts,
            target_solpts=self.coarse_solpts
        ).flatten()
        base_coarse = state_coarse.to(torch.float64).reshape(rhs_coarse.shape)
        self.device = base.device

        fine_action = rhs.linearize(base) if hasattr(rhs, "linearize") else None
        def J(v):
            was_numpy = isinstance(v, numpy.ndarray)
            v_tensor = torch.as_tensor(v, dtype=base.dtype, device=base.device)
            out = fine_action(v_tensor).reshape(v_tensor.shape)
            if was_numpy:
                return out.detach().cpu().numpy()
            return out

        def A(v):
            was_numpy = isinstance(v, numpy.ndarray)
            v_tensor = torch.as_tensor(v, dtype=base.dtype, device=base.device)
            out = alpha * v_tensor - beta * J(v_tensor)
            if was_numpy:
                return out.detach().cpu().numpy()
            return out
        self.A = A

        coarse_action = rhs_coarse.linearize(base_coarse) if hasattr(rhs_coarse, "linearize") else None
        def J_coarse(v):
            was_numpy = isinstance(v, numpy.ndarray)
            v_tensor = torch.as_tensor(v, dtype=base_coarse.dtype, device=base_coarse.device)
            out = coarse_action(v_tensor).reshape(v_tensor.shape)
            if was_numpy:
                return out.detach().cpu().numpy()
            return out

        def A_coarse(v):
            was_numpy = isinstance(v, numpy.ndarray)
            v_tensor = torch.as_tensor(v, dtype=base_coarse.dtype, device=base_coarse.device)
            out = alpha * v_tensor - beta * J_coarse(v_tensor)
            if was_numpy:
                return out.detach().cpu().numpy()
            return out
        self.A_coarse = A_coarse

    def __apply__(
        self, vec: Tensor, 
        x0: Tensor | None = None, 
        verbose: int | None = None) -> Tensor:
        return self.p_mg(
            r=vec,
            A=self.A,
            A_coarse=self.A_coarse,
            smoother=self.rk4_smoother
        )

    def rk4_smoother(
        self,
        r,
        A,
        reduction_tolerance: float = 1e-1,
        max_steps: int = 100,
        max_time: float = 3600.0,
        tau: float = 0.5,
        step: float = 1e-2,
    ):
        was_numpy = isinstance(r, numpy.ndarray)
        r_t = torch.as_tensor(r, dtype=torch.float64)
        z = torch.zeros_like(r_t)
        t = 0.0
        steps_taken = 0

        while steps_taken < max_steps and t < max_time - step:
            k1 = r_t - A(z)
            print(f"Smoother reduction of {numpy.linalg.norm(k1):.2e}")
            k2 = r_t - A(z + 0.5 * step * k1)
            k3 = r_t - A(z + 0.5 * step * k2)
            k4 = r_t - A(z + step * k3)
            z = z + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += step
            steps_taken += 1

        if was_numpy:
            return z.detach().cpu().numpy(), steps_taken
        return z, steps_taken
    
    def p_mg(
            self,
            r: NDArray,
            A: Callable[[NDArray], NDArray],
            A_coarse: Callable[[NDArray], NDArray],
            smoother,
            smoother_reduction_tolerance=1e-8,
            smoother_max_steps=100,
            smoother_max_time=3600,
            smoother_step=1e-4,
            coarse_solve_tolerance=1e-8,
            coarse_max_steps=100,
        ):
        r = torch.as_tensor(r, dtype=torch.float64, device=getattr(self, "device", None))
        # Smoother steps
        z, num_t = smoother(
            r,
            A,
            smoother_reduction_tolerance,
            smoother_max_steps,
            smoother_max_time,
            smoother_step
        )
        res = r - A(z)

        # Interpolate fine -> coarse
        r_c = self.interpolate(
            state=res.reshape(3, self.rhs.shape[1], self.rhs.shape[1], self.fine_solpts**2),
            source_solpts=self.fine_solpts,
            target_solpts=self.coarse_solpts
        ).flatten()

        # Coarse-grid solve
        x0_c = torch.zeros_like(r_c)
        e_c, _, _, _, _, _ = fgmres(
	    A_coarse,
	    r_c,
	    x0=x0_c,
	    tol=coarse_solve_tolerance,
	    restart=50,
	    maxiter=coarse_max_steps,
	    preconditioner=None,
	    verbose=True
	)

        # Interpolate coarse -> fine
        e_f = self.interpolate(
            state=e_c.reshape(3, self.rhs.shape[1], self.rhs.shape[1], self.fine_solpts**2),
            source_solpts=self.coarse_solpts,
            target_solpts=self.fine_solpts
        ).flatten()

        # Coarse-grid correction
        res_f = e_f + res

        # Smoother steps
        z, num_t = smoother(
            r,
            A,
            smoother_reduction_tolerance,
            max_steps,
            tau
        )

        return z

    def interpolate(
        self,
        state,
        source_solpts: int,
        target_solpts: int,
    ):
        """
        Interpolate state from source solution point count to target
        solution point count.
        """
        target_nodes = self.get_gl_nodes(target_solpts)
        source_nodes = self.get_gl_nodes(source_solpts)
        I = self.Lagrange_matrix(target_nodes, source_nodes)
        P = numpy.kron(I, I)
        num_eq, nx, ny, _ = state.shape
        sol_flat = state.reshape(num_eq * nx * ny, -1)
        sol_interp = sol_flat @ P.T

        return sol_interp.reshape(num_eq, nx, ny, -1)

    def Lagrange_matrix(
        self,
        target_nodes,
        source_nodes
    ):
        """
        Construct Lagrange matrix for interpolation.
        """
        nt = len(target_nodes)
        ns = len(source_nodes)
        x_s = source_nodes[None, :]
        x_t = target_nodes[:, None]

        L = numpy.empty((nt, ns))

        for i in range(ns):
            others = numpy.delete(source_nodes, i)
            denom = numpy.prod(source_nodes[i] - others)
            numer = numpy.prod(x_t - others, axis=1)

            L[:, i] = numer / denom

        return L

    def get_gl_nodes(
        self,
        p
    ):
        nodes, _ = sp.roots_legendre(p)
        return numpy.array([float(n) for n in nodes])

@register_preconditioner("multigrid")
def _build(ctx: PreconditionerContext) -> Multigrid:
    return Multigrid(ctx.rhs.full, ctx.context.real_dtype, ctx.fields_shape, ctx.config, rhs_coarse=ctx.rhs_coarse)
