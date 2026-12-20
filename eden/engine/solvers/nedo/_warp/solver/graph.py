# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
from dataclasses import replace
from weakref import proxy

import torch
import warp as wp

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.energy import scalar_terms
from eden.engine.solvers.nedo._warp.solver.recorded import (
    EE_COUNT,
    ITER,
    REFRESH,
    UPDATED,
    VT_COUNT,
    RecordedGraph,
    _predictor_advance,
    _predictor_init,
)
from eden.engine.solvers.nedo._warp.state import BodyContact, ContactPairs, ContactPlanes, State
from eden.engine.solvers.nedo.garment_compat import launch_qd


class IterationGraph(RecordedGraph):
    """Cloth graph with prescribed body motion."""

    joint = False

    def read(self, control, measure):
        terms = {}
        if measure:
            # Energies use the previous position, so complete the velocity
            # update only after the diagnostic pass on these frames.
            s = self.state
            _, energies = self.energy.evaluate(
                s.candidate,
                s.inertial,
                s.positions,
                self.body,
                cloth_pairs=self.active_pairs(),
                body_stiffness=None,
                cloth_stiffness=None,
            )
            terms = scalar_terms(energies)
            self._launch_finish()
        return self.state.positions, control.body_next, terms

    def __init__(self, solver, state, control):
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.network = solver.inference_network()
        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
        )
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.planes().clone() if isinstance(contact, BodyContact) else contact.clone()

        self.energy = solver.energy

    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        self._init_contacts(solver.detector, state.collision_snapshot, solver.config.query_radius)
        # A relaxed initial guess must never alias the inertial energy target.
        if solver.config.predictor_stretch is not None or (
            solver.config.initialization != "inertial" and solver.model.config.gravity != 0.0
        ):
            self._init_predictor()
            self.pred_target = torch.empty_like(state.positions)
        else:
            self.pred_target = None

        num_components = len(solver.body_query.components) if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=device)

    def _launch_finish(self):
        state = self.state
        launch_qd(
            garment.finish,
            len(state.positions),
            [
                state.candidate,
                state.positions,
                state.velocity,
                state.previous_velocity,
                self.status,
                self.finish_flag,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    def load_controls(self, control):
        torch._foreach_copy_(
            [self.control.body_current, self.control.body_next], [control.body_current, control.body_next]
        )

    def load(self, state, control):
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend((self.body.collision_points, self.body.collision_displacement, self.body.collision_normals))
            sources.extend((contact.collision_points, contact.collision_displacement, contact.collision_normals))
            if self.solver.body_query is not None:
                self.solver.body_query.invalidate_cache(self.body_prev_faces)
            else:
                self.body_prev_faces.fill_(-1)
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        self.status[ITER].fill_(state.iteration)
        self.status[UPDATED].zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.control.body_next, merged=len(body_query.components) == 1)

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        if solver.body_query is not None:
            cull_radius = max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius)
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
                max_dist=1.0e8,
                cull_radius=cull_radius,
                prev_faces=self.body_prev_faces,
                refit=False,
            )
        self.status[REFRESH : REFRESH + 1].zero_()
        target = state.inertial if self.pred_target is None else self.pred_target
        solver.predict(state.positions, state.velocity, state.previous_velocity, state.inertial, target)
        projection = solver.dat.project(
            self.snapshot,
            target,
            state.positions,
            pair_counts=self.pair_counts,
        )
        state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        if self.pred_target is not None:
            wp.launch(
                _predictor_init,
                1,
                inputs=[
                    wp.from_torch(projection.needs_refresh),
                    self.pred_remaining_wp,
                    self.status_wp,
                    self.pred_cond_wp,
                    7,
                ],
            )
            wp.capture_while(self.pred_cond_wp, self._predictor_step)
        self.condition.copy_(1 - self.status[REFRESH : REFRESH + 1])

    def _predictor_step(self):
        projection = self.solver.dat.project(
            self.snapshot,
            self.pred_target,
            self.state.candidate,
            pair_counts=self.pair_counts,
        )
        self.state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    def iteration(self):
        state = self.state
        solver = self.solver
        current = state.candidate
        gradient = self.energy.gradient(
            current,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts,
            body_stiffness=None,
            cloth_stiffness=None,
            reference=self.snapshot.reference,
        )
        update, history = self.network(
            gradient=gradient[None],
            history=state.history,
            pinned=solver.model.pinned,
            graph=solver.graph,
        )
        projection = solver.dat.project(self.snapshot, current + update[0], current, pair_counts=self.pair_counts)
        proposal = projection.positions
        arrays = [
            tensor.reshape(-1, 3)
            for tensor in (
                current,
                proposal,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
            )
        ]
        launch_qd(
            garment.accept,
            len(current),
            [*arrays, self.status, self.condition, self.no_refresh, float(solver.max_log_scale)],
        )
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)

    def active_pairs(self) -> ContactPairs:
        vt_count = self.last_status[VT_COUNT]
        ee_count = self.last_status[EE_COUNT]
        return ContactPairs(
            self.pairs.vertex_ids[:vt_count],
            self.pairs.face_ids[:vt_count],
            self.pairs.edge_a[:ee_count],
            self.pairs.edge_b[:ee_count],
        )
